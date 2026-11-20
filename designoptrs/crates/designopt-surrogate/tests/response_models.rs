//! Behavioral qualification of native response fits and numerical result signals.

use designopt_surrogate::*;
use ndarray::{Array2, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Compare finite numerical values with a direct absolute error bound.
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "{actual} != {expected} within {tolerance}"
    );
}

/// A weighted finite-row fit recovers the line and preserves it after a failed replacement fit.
#[test]
fn linear_weights_filter_rows_and_preserve_successful_state() {
    let x = array![[0.0], [1.0], [2.0], [f64::NAN]];
    let y = array![[1.0], [3.0], [5.0], [100.0]];
    let w = array![1.0, 2.0, 1.0, 7.0];
    let mut model = LinearSurrogate::default();
    model
        .fit_weighted(x.view(), y.view(), Some(w.view()))
        .unwrap();
    close(
        model.predict(array![[0.5]].view()).unwrap().mean[[0, 0]],
        2.0,
        1e-12,
    );
    assert_eq!(model.training_data().unwrap().accepted_rows, vec![0, 1, 2]);
    assert_eq!(model.diagnostics.as_ref().unwrap().rank, 2);
    assert!(
        model
            .predict(array![[0.5]].view())
            .unwrap()
            .standard_deviation
            .is_none()
    );
    assert!(
        model
            .fit(array![[f64::NAN]].view(), array![[1.0]].view())
            .is_err()
    );
    close(
        model.predict(array![[0.5]].view()).unwrap().mean[[0, 0]],
        2.0,
        1e-12,
    );
    model
        .update(array![[3.0]].view(), array![[7.0]].view())
        .unwrap();
    close(
        model.predict(array![[4.0]].view()).unwrap().mean[[0, 0]],
        9.0,
        1e-12,
    );
    model.options.include_intercept = false;
    close(
        model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]],
        1.0,
        1e-12,
    );
}

/// Rank-deficient linear least squares uses a minimum-norm coefficient vector.
#[test]
fn linear_minimum_norm_and_correlated_observation_weights_are_usable() {
    let x = array![[1.0, 1.0], [2.0, 2.0]];
    let y = array![[2.0], [4.0]];
    let mut model = LinearSurrogate::new(LinearOptions {
        include_intercept: false,
        ..LinearOptions::default()
    });
    model
        .fit_generalized(x.view(), y.view(), array![[2.0, 0.5], [0.5, 1.0]].view())
        .unwrap();
    let beta = model.coefficients().unwrap();
    close(beta[[0, 0]], 1.0, 1e-12);
    close(beta[[1, 0]], 1.0, 1e-12);
    assert!(
        model
            .fit_generalized(x.view(), y.view(), array![[1.0, 2.0], [2.0, 1.0]].view())
            .is_err()
    );
}

/// A total-degree quadratic reproduces interactions and preserves empty prediction widths.
#[test]
fn polynomial_basis_recovers_interactions_and_enforces_term_budget() {
    let x = Array2::from_shape_fn((9, 2), |(i, j)| {
        if j == 0 {
            (i / 3) as f64 - 1.0
        } else {
            (i % 3) as f64 - 1.0
        }
    });
    let y = Array2::from_shape_fn((9, 2), |(i, j)| {
        if j == 0 {
            2.0 + x[[i, 0]].powi(2) + 3.0 * x[[i, 0]] * x[[i, 1]]
        } else {
            x[[i, 1]] - x[[i, 0]]
        }
    });
    let mut model = PolynomialSurrogate::default();
    model.fit(x.view(), y.view()).unwrap();
    let p = model.predict(array![[0.2, -0.3]].view()).unwrap();
    close(p.mean[[0, 0]], 1.86, 1e-12);
    close(p.mean[[0, 1]], -0.5, 1e-12);
    assert_eq!(
        model
            .predict(Array2::zeros((0, 2)).view())
            .unwrap()
            .mean
            .dim(),
        (0, 2)
    );
    assert_eq!(
        model.predict_selected(x.view(), &[]).unwrap().mean.dim(),
        (9, 0)
    );
    assert!(polynomial_exponents(20, 20, 100).is_err());
}

/// Every kernel satisfies a closed-form one-observation posterior and response-noise identity.
#[test]
fn gaussian_process_distinguishes_response_and_latent_variance_for_all_kernels() {
    for kernel in [
        GaussianKernel::SquaredExponential,
        GaussianKernel::Exponential,
        GaussianKernel::Matern32,
        GaussianKernel::Matern52,
        GaussianKernel::RationalQuadratic,
    ] {
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            kernel,
            basis: GaussianBasis::Zero,
            standardize: false,
            kernel_candidates: None,
            basis_candidates: None,
            length_scales: vec![1.0],
            signal_standard_deviation: Some(1.0),
            noise_standard_deviation: Some(0.5),
            noise_standard_deviation_lower_bound: Some(1e-3),
            optimize_hyperparameters: false,
            ..GaussianProcessOptions::default()
        });
        model
            .fit(array![[0.0]].view(), array![[0.0]].view())
            .unwrap();
        assert!(model.n_predictors().is_none());
        let response = model.predict(array![[0.0], [1e100]].view()).unwrap();
        let latent = model.predict_latent(array![[0.0], [1e100]].view()).unwrap();
        close(
            latent.standard_deviation.as_ref().unwrap()[[0, 0]].powi(2),
            0.2,
            1e-13,
        );
        for i in 0..2 {
            close(
                response.standard_deviation.as_ref().unwrap()[[i, 0]].powi(2)
                    - latent.standard_deviation.as_ref().unwrap()[[i, 0]].powi(2),
                0.25,
                1e-12,
            );
        }
        close(
            latent.standard_deviation.as_ref().unwrap()[[1, 0]],
            1.0,
            1e-12,
        );
        assert_eq!(response.uncertainty_kind, Some(UncertaintyKind::Response));
        assert_eq!(latent.uncertainty_kind, Some(UncertaintyKind::Latent));
    }
}

/// A failed optimizer triggers configured fitted recovery. Invalid deviations preserve the last successful fit.
#[test]
fn gaussian_process_reports_fallback_and_keeps_the_last_valid_fit() {
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        fallback_options: GaussianFallbackOptions {
            optimize_hyperparameters: false,
            ..Default::default()
        },
        standardize: false,
        ..Default::default()
    })
    .with_covariance_optimizer(
        "nonconverged fixture",
        |_: &mut GaussianCovarianceProblem<'_>| {
            Ok(GaussianCovarianceSolution::nonconverged(
                "fixture iteration limit",
            ))
        },
    )
    .unwrap();
    model
        .fit(array![[0.0], [0.0]].view(), array![[1.0], [1.0]].view())
        .unwrap();
    let diagnostics = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert!(diagnostics.used_fallback);
    assert!(diagnostics.primary_failure.is_some());
    close(
        model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]],
        1.0,
        1e-10,
    );
    model.options.noise_standard_deviation = Some(-1.0);
    assert!(
        model
            .fit(array![[0.0]].view(), array![[3.0]].view())
            .is_err()
    );
    close(
        model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]],
        1.0,
        1e-10,
    );
}

/// Each radial basis interpolates distinct observations. Polynomial tails reproduce affine trends.
#[test]
fn radial_models_interpolate_and_reject_singular_centers() {
    let x = array![[-1.0], [0.0], [1.0]];
    let y = array![[-1.0], [1.0], [3.0]];
    for basis in [
        RadialBasis::Gaussian,
        RadialBasis::InverseMultiquadric,
        RadialBasis::Multiquadric,
        RadialBasis::Linear,
        RadialBasis::Cubic,
        RadialBasis::ThinPlateSpline,
    ] {
        let mut model = RadialBasisSurrogate::new(RadialBasisOptions {
            basis,
            tail: RadialTail::Linear,
            ..RadialBasisOptions::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        close(
            model.predict(array![[0.25]].view()).unwrap().mean[[0, 0]],
            1.5,
            1e-11,
        );
    }
    let mut model = RadialBasisSurrogate::default();
    assert!(
        model
            .fit(array![[0.0], [0.0]].view(), array![[0.0], [1.0]].view())
            .is_err()
    );
}

/// Protects the checked Cholesky route of positive-definite radial systems without a tail.
/// Well-separated Gaussian and inverse multiquadric centers interpolate and report full system rank.
#[test]
fn positive_definite_radial_systems_interpolate_with_full_rank() {
    let x = array![[-2.0], [0.0], [2.0]];
    let y = array![[1.0], [-1.0], [3.0]];
    for basis in [RadialBasis::Gaussian, RadialBasis::InverseMultiquadric] {
        let mut model = RadialBasisSurrogate::new(RadialBasisOptions {
            basis,
            standardize: false,
            ..RadialBasisOptions::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        assert_eq!(model.diagnostics.as_ref().unwrap().system_rank, 3);
        let mean = model.predict(x.view()).unwrap().mean;
        for row in 0..3 {
            close(mean[[row, 0]], y[[row, 0]], 1e-12);
        }
    }
}

/// Weighted diagnostics exclude zero-weight rows except maximum error and retain undefined-ratio signals.
#[test]
fn regression_metrics_keep_weighting_and_undefined_signals_truthful() {
    let metrics = regression_metrics(
        array![[1.0], [3.0], [-10.0]].view(),
        array![[0.0], [2.0], [100.0]].view(),
        Some(array![1.0, 1.0, 0.0].view()),
        Some(1),
    )
    .unwrap();
    close(metrics.mae[0], 1.0, 1e-12);
    close(metrics.maximum_error[0], 110.0, 1e-12);
    close(metrics.r_squared[0], 0.0, 1e-12);
    close(metrics.explained_variance[0], 1.0, 1e-12);
    assert!(metrics.invalid_log_outputs.is_empty());
    assert!(metrics.adjusted_r_squared[0].is_nan());
    let constant = regression_metrics(
        array![[2.0], [2.0]].view(),
        array![[2.0], [2.0]].view(),
        None,
        None,
    )
    .unwrap();
    assert!(constant.r_squared[0].is_nan());
}

/// Held-out predictions remain in original order, and quadratic model selection uses original-unit error.
#[test]
fn cross_validation_preserves_rows_and_selects_the_better_model() {
    let x = Array2::from_shape_fn((12, 1), |(i, _)| i as f64 / 11.0);
    let y = x.mapv(|v| 1.0 + v * v);
    let options = CrossValidationOptions {
        folds: 3,
        training_weights: Some(ValidationTrainingWeights::Observation(Array1::from_iter(
            (1..=12).map(|i| i as f64),
        ))),
        diagnostic_weights: Some(Array1::from_iter((1..=12).map(|i| i as f64))),
        ..CrossValidationOptions::default()
    };
    let result =
        cross_validate(PolynomialSurrogate::default, x.view(), y.view(), &options).unwrap();
    assert_eq!(result.model_fits, 4);
    for i in 0..12 {
        close(result.predictions[[i, 0]], y[[i, 0]], 1e-11);
    }
    let mut candidates = vec![
        ModelCandidate::new("linear", || Box::new(LinearSurrogate::default())),
        ModelCandidate::new("quadratic", || Box::new(PolynomialSurrogate::default())),
    ];
    let result = select_model(
        &mut candidates,
        x.view(),
        y.view(),
        &ModelSelectionOptions {
            validation: options,
            ..ModelSelectionOptions::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(result.selected_index, 1);
    assert_eq!(result.model_fits, 7);
}

use ndarray::Array1;

/// Native nonlinear least squares fits a custom exponential response and reports configured numerical recovery.
#[test]
fn nonlinear_custom_responses_fit_and_fallbacks_remain_visible() {
    use std::rc::Rc;
    let x = Array2::from_shape_fn((10, 1), |(i, _)| i as f64 / 9.0);
    let y = x.mapv(|v| 1.7 * (0.8 * v).exp());
    let response: NonlinearResponse =
        Rc::new(|p, x| Ok(x.column(0).mapv(|v| p[0] * (p[1] * v).exp())));
    let mut model = NonlinearSurrogate::with_response(
        NonlinearOptions {
            initial_parameters: NonlinearInitialParameters::Shared(vec![1.0, 0.0]),
            fit_failure_action: FitFailureAction::Error,
            ..NonlinearOptions::default()
        },
        response.clone(),
        None,
    )
    .unwrap();
    model.fit(x.view(), y.view()).unwrap();
    close(
        model.predict(array![[0.4]].view()).unwrap().mean[[0, 0]],
        1.7 * 0.32_f64.exp(),
        1e-7,
    );
    assert!(!model.diagnostics[0].used_fallback);
    let mut fallback = NonlinearSurrogate::with_response(
        NonlinearOptions {
            initial_parameters: NonlinearInitialParameters::Shared(vec![1.0, 0.0]),
            maximum_iterations: 1,
            ..NonlinearOptions::default()
        },
        response,
        None,
    )
    .unwrap();
    fallback.fit(x.view(), y.view()).unwrap();
    assert!(fallback.diagnostics[0].used_fallback);
    assert!(fallback.diagnostics[0].primary_failure.is_some());
}

/// Kernel ridge has its analytic one-point solution and does not invent predictive uncertainty.
#[test]
fn kernel_ridge_observation_weights_have_the_stated_regularization_scale() {
    let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
        alpha: 1.0,
        standardize: false,
        ..KernelRidgeOptions::default()
    });
    model
        .fit_weighted(
            array![[0.0]].view(),
            array![[3.0]].view(),
            Some(array![2.0].view()),
        )
        .unwrap();
    let prediction = model.predict(array![[0.0]].view()).unwrap();
    close(prediction.mean[[0, 0]], 2.0, 1e-12);
    assert!(prediction.standard_deviation.is_none());
}

/// Trees recover a step and forests reproduce seed-controlled ensembles without probabilistic uncertainty claims.
#[test]
fn weighted_trees_and_bootstrap_forests_predict_piecewise_responses() {
    let x = array![[0.0], [0.2], [0.8], [1.0]];
    let y = array![[1.0], [1.0], [5.0], [5.0]];
    let mut tree = RegressionTreeSurrogate::default();
    tree.fit(x.view(), y.view()).unwrap();
    let prediction = tree.predict(array![[0.1], [0.9]].view()).unwrap();
    close(prediction.mean[[0, 0]], 1.0, 1e-12);
    close(prediction.mean[[1, 0]], 5.0, 1e-12);
    assert_eq!(tree.node_counts, vec![3]);
    let options = EnsembleTreeOptions {
        trees: 12,
        ..EnsembleTreeOptions::default()
    };
    let mut first = EnsembleTreeSurrogate::new(options.clone());
    let mut second = EnsembleTreeSurrogate::new(options);
    first.fit(x.view(), y.view()).unwrap();
    second.fit(x.view(), y.view()).unwrap();
    assert_eq!(
        first.predict(x.view()).unwrap(),
        second.predict(x.view()).unwrap()
    );
}

/// Protects a regression: without standardization the default gamma used the mean square, 3/14, and the model smoothed the peak away.
/// scikit-learn `gamma="scale"` uses the variance, so gamma is 1.5 here and its prediction at x=2 is 0.9.
#[test]
fn support_vector_default_gamma_uses_the_variance_without_standardization() {
    let x = array![[1.0], [2.0], [3.0]];
    let y = array![[0.0], [1.0], [0.0]];
    let predict_at_peak = |gamma: Option<f64>| {
        let mut model = SupportVectorSurrogate::new(SupportVectorRegressionOptions {
            standardize: false,
            gamma,
            ..SupportVectorRegressionOptions::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        model.predict(array![[2.0]].view()).unwrap().mean[[0, 0]]
    };
    assert_eq!(predict_at_peak(None), predict_at_peak(Some(1.5)));
    close(predict_at_peak(None), 0.9, 1e-4);
}

/// Native epsilon-insensitive regression recovers a line within the requested response tolerance.
#[test]
fn support_vector_regression_fits_a_known_line_and_exposes_dual_evidence() {
    let x = array![[-2.0], [-1.0], [0.0], [1.0], [2.0]];
    let y = x.mapv(|v| 1.0 + 2.0 * v);
    let mut model = SupportVectorSurrogate::new(SupportVectorRegressionOptions {
        kernel: RegressionKernel::Linear,
        c: 10.0,
        epsilon: 0.0,
        standardize: false,
        ..SupportVectorRegressionOptions::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    close(
        model.predict(array![[0.3]].view()).unwrap().mean[[0, 0]],
        1.6,
        1e-7,
    );
    assert!(model.diagnostics[0].converged);
    assert!(model.diagnostics[0].equality_residual < 1e-12);
    let mut constant = SupportVectorSurrogate::default();
    constant
        .fit(array![[0.0]].view(), array![[3.0]].view())
        .unwrap();
    close(
        constant.predict(array![[2.0]].view()).unwrap().mean[[0, 0]],
        3.0,
        1e-12,
    );
}

/// Both network connection patterns fit a smooth response and reproduce their seeded initialization/training path.
#[test]
fn native_neural_networks_fit_nonlinear_responses_with_reproducible_seeds() {
    let x = Array2::from_shape_fn((15, 1), |(i, _)| -1.0 + i as f64 / 7.0);
    let y = x.mapv(|v| (1.7 * v).sin());
    for connections in [
        NeuralConnections::FeedForward,
        NeuralConnections::CascadeForward,
    ] {
        let options = NeuralNetworkOptions {
            hidden_layer_sizes: vec![4, 3],
            activation: NeuralActivation::Tanh,
            connections,
            standardize_outputs: true,
            l2_regularization: 1e-8,
            maximum_iterations: 300,
            ..NeuralNetworkOptions::default()
        };
        let mut first = NeuralNetworkSurrogate::new(options.clone());
        let mut second = NeuralNetworkSurrogate::new(options);
        first.fit(x.view(), y.view()).unwrap();
        second.fit(x.view(), y.view()).unwrap();
        let query = array![[-0.4], [0.3]];
        let p = first.predict(query.view()).unwrap();
        close(p.mean[[0, 0]], (-0.68_f64).sin(), 2e-2);
        close(p.mean[[1, 0]], 0.51_f64.sin(), 2e-2);
        assert_eq!(p, second.predict(query.view()).unwrap());
        assert!(p.standard_deviation.is_none());
    }
}

/// A candidate whose squared score overflows cannot prevent selection of a healthy finite-loss model.
#[test]
fn model_selection_excludes_numerical_scoring_failures_with_evidence() {
    let x = array![[0.0], [0.0]];
    let y = array![[1e155], [1e155]];
    let mut candidates = vec![
        ModelCandidate::new("zero response", || {
            Box::new(LinearSurrogate::new(LinearOptions {
                include_intercept: false,
                ..LinearOptions::default()
            }))
        }),
        ModelCandidate::new("constant response", || Box::new(LinearSurrogate::default())),
    ];
    let options = ModelSelectionOptions {
        validation: CrossValidationOptions {
            folds: 2,
            shuffle: false,
            ..CrossValidationOptions::default()
        },
        ..ModelSelectionOptions::default()
    };
    let selected = select_model(&mut candidates, x.view(), y.view(), &options, None).unwrap();
    assert_eq!(selected.selected_index, 1);
    assert!(selected.scores[0].loss.is_none());
    assert!(
        selected.scores[0]
            .numerical_failure
            .as_ref()
            .unwrap()
            .contains("MSE")
    );
    assert_eq!(selected.scores[1].loss, Some(0.0));
    assert!(selected.model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]].is_finite());
}

/// Ridge regularization preserves the absolute observation-weight scale in vector, generalized, and polynomial fits.
#[test]
fn ridge_objectives_preserve_absolute_observation_weights() {
    let mut linear = LinearSurrogate::new(LinearOptions {
        include_intercept: false,
        ridge: 1.0,
        ..LinearOptions::default()
    });
    linear
        .fit_weighted(
            array![[1.0]].view(),
            array![[2.0]].view(),
            Some(array![4.0].view()),
        )
        .unwrap();
    close(linear.coefficients().unwrap()[[0, 0]], 1.6, 1e-12);
    linear
        .fit_generalized(
            array![[1.0]].view(),
            array![[2.0]].view(),
            array![[4.0]].view(),
        )
        .unwrap();
    close(linear.coefficients().unwrap()[[0, 0]], 1.6, 1e-12);
    let mut polynomial = PolynomialSurrogate::new(PolynomialOptions {
        degree: 1,
        ridge: 1.0,
        ..PolynomialOptions::default()
    });
    polynomial
        .fit_weighted(
            array![[-1.0], [0.0], [1.0]].view(),
            array![[-2.0], [0.0], [2.0]].view(),
            Some(array![4.0, 4.0, 4.0].view()),
        )
        .unwrap();
    close(
        polynomial.predict(array![[1.0]].view()).unwrap().mean[[0, 0]],
        16.0 / 9.0,
        1e-12,
    );
}

/// Extreme finite length and alpha scales preserve representable Gaussian covariance limits.
#[test]
fn gaussian_kernels_preserve_extreme_finite_scaled_distances_and_large_alpha_limits() {
    let large_alpha = GaussianKernel::RationalQuadratic
        .covariance(
            array![0.0].view(),
            array![1.0].view(),
            array![1.0].view(),
            1e308,
        )
        .unwrap();
    close(large_alpha, (-0.5_f64).exp(), 1e-12);
    let opposite = GaussianKernel::SquaredExponential
        .covariance(
            array![1e308].view(),
            array![-1e308].view(),
            array![1e308].view(),
            1.0,
        )
        .unwrap();
    close(opposite, (-2.0_f64).exp(), 1e-12);
    let slow_decay = GaussianKernel::RationalQuadratic
        .covariance(
            array![1e308].view(),
            array![-1e308].view(),
            array![1e-308].view(),
            1e-308,
        )
        .unwrap();
    close(slow_decay, 1.0, 1e-12);
}

/// A tree separates an exclusive-or pattern although no single first split lowers the error.
/// This protects the scikit-learn rule that accepts a zero-decrease split when no decrease is required.
#[test]
fn regression_tree_fits_exclusive_or_pattern() {
    let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let y = array![[0.0], [1.0], [1.0], [0.0]];
    let mut tree = RegressionTreeSurrogate::default();
    tree.fit(x.view(), y.view()).unwrap();
    assert_eq!(tree.predict(x.view()).unwrap().mean, y);
}

/// Protects against a regression of the network defaults that DesignOptPy also uses.
/// The base uses hyperbolic-tangent units with standardized inputs and outputs, and the cascade
/// network keeps its own iteration limit.
#[test]
fn network_defaults_follow_the_shared_base() {
    let base = NeuralNetworkOptions::default();
    assert_eq!(base.hidden_layer_sizes, vec![10]);
    assert_eq!(base.activation, NeuralActivation::Tanh);
    assert_eq!(base.maximum_iterations, 1000);
    assert_eq!(base.l2_regularization, 0.0);
    assert!(base.standardize_inputs && base.standardize_outputs);
    let x = Array2::from_shape_fn((15, 1), |(i, _)| -1.0 + i as f64 / 7.0);
    let y = x.mapv(|v| (1.7 * v).sin());
    let mut model = NeuralNetworkSurrogate::new(base);
    model.fit(x.view(), y.view()).unwrap();
    let fitted = model.predict(x.view()).unwrap().mean;
    let largest_error = (&fitted - &y).iter().fold(0.0_f64, |a, e| a.max(e.abs()));
    assert!(largest_error < 0.15, "{largest_error}");
    let cascade = NeuralNetworkOptions::cascade_forward();
    assert_eq!(cascade.activation, NeuralActivation::Tanh);
    assert_eq!(cascade.maximum_iterations, 500);
    assert!(cascade.standardize_outputs);
}

/// Protects against a regression to a support-vector solver that stops at its iteration limit.
/// With C = 100 and epsilon = 0.01 on 80 smooth rows, the earlier exhaustive pair solver used all
/// 10000 iterations, and the default `allow_nonconvergence = false` turned that into an error.
/// Second-order working-set selection reaches the default maximal violating pair gap.
#[test]
fn support_vector_regression_converges_with_a_large_penalty() {
    let x = Array2::from_shape_fn((80, 2), |(i, j)| {
        ((i * (j + 3)) as f64 * 0.618_033_988_75) % 1.0
    });
    let y = Array2::from_shape_fn((80, 1), |(i, _)| {
        (6.0 * x[[i, 0]]).sin() + x[[i, 1]] * x[[i, 1]]
    });
    let options = SupportVectorRegressionOptions {
        c: 100.0,
        epsilon: 0.01,
        ..SupportVectorRegressionOptions::default()
    };
    let tolerance = options.tolerance;
    let mut model = SupportVectorSurrogate::new(options);
    model.fit(x.view(), y.view()).unwrap();
    let evidence = &model.diagnostics[0];
    assert!(evidence.converged);
    assert!(evidence.maximum_violation <= tolerance);
    assert!(evidence.equality_residual < 1e-10);
    let fitted = model.predict(x.view()).unwrap().mean;
    let largest_error = (&fitted - &y).iter().fold(0.0_f64, |a, e| a.max(e.abs()));
    assert!(largest_error < 0.05, "{largest_error}");
}

/// Protects against support-vector regression that reports convergence from a drifted gradient.
/// Two designs 1e-8 apart and C = 1e16 make the dual variables near 1e15, so each rounded update
/// changes the stored variables by a different amount than the requested step. The solver used to
/// certify a gap of 4.3e-7 while the equality residual was 0.89 and the fit missed the data by 1.2.
/// No point at this scale can meet the 1e-6 tolerance, so the fit must not report convergence.
#[test]
fn support_vector_regression_does_not_certify_a_gap_that_roundoff_hides() {
    let x = array![[0.0], [1e-8], [0.5], [1.0]];
    let y = array![[0.0], [1.0], [0.3], [0.2]];
    let options = SupportVectorRegressionOptions {
        c: 1e16,
        epsilon: 0.0,
        gamma: Some(1.0),
        standardize: false,
        ..SupportVectorRegressionOptions::default()
    };
    assert!(
        SupportVectorSurrogate::new(options.clone())
            .fit(x.view(), y.view())
            .is_err()
    );
    let mut model = SupportVectorSurrogate::new(SupportVectorRegressionOptions {
        allow_nonconvergence: true,
        ..options
    });
    model.fit(x.view(), y.view()).unwrap();
    assert!(!model.diagnostics[0].converged);
}

/// Protects the opt-in warm start of network updates and the seeded default.
/// An update that adds a row on the fitted response starts from the previous parameters, mapped to the new
/// standardization. It then needs fewer iterations than the seeded start on the same rows, and the default
/// update and an explicit fit report a seeded start.
#[test]
fn network_updates_warm_start_only_when_requested() {
    let x = Array2::from_shape_fn((60, 2), |(i, j)| {
        ((i * (j + 3) + 1) as f64 * 0.618_033_988_75) % 1.0
    });
    let y = Array2::from_shape_fn((60, 1), |(i, _)| {
        (-3.0 * ((x[[i, 0]] - 0.3).powi(2) + (x[[i, 1]] - 0.6).powi(2))).exp()
            + x[[i, 0]] * x[[i, 1]]
    });
    let options = NeuralNetworkOptions::default();
    let mut cold = NeuralNetworkSurrogate::new(options.clone());
    cold.fit(x.view(), y.view()).unwrap();
    assert_eq!(cold.warm_started(), Some(false));
    let new_x = array![[0.37, 0.52]];
    let new_y = cold.predict(new_x.view()).unwrap().mean;
    let mut warm = NeuralNetworkSurrogate::new(NeuralNetworkOptions {
        warm_start_updates: true,
        ..options
    });
    warm.fit(x.view(), y.view()).unwrap();
    assert_eq!(warm.warm_started(), Some(false));
    cold.update(new_x.view(), new_y.view()).unwrap();
    warm.update(new_x.view(), new_y.view()).unwrap();
    assert_eq!(cold.warm_started(), Some(false));
    assert_eq!(warm.warm_started(), Some(true));
    let warm_iterations = warm.diagnostics.as_ref().unwrap().iterations;
    let cold_iterations = cold.diagnostics.as_ref().unwrap().iterations;
    assert!(
        warm_iterations < cold_iterations,
        "{warm_iterations} {cold_iterations}"
    );
    let fitted = warm.predict(x.view()).unwrap().mean;
    let largest_error = (&fitted - &y).iter().fold(0.0_f64, |a, e| a.max(e.abs()));
    assert!(largest_error < 0.15, "{largest_error}");
}

/// Protects against a regression of the network start to small Gaussian weights with zero biases.
/// That start made every unit an almost linear, odd function, and the base network left that
/// symmetric start too slowly: on this smooth two-coordinate response its holdout error was more than
/// ten times larger. The Glorot uniform start with random biases reaches a small holdout error.
#[test]
fn base_network_start_fits_a_smooth_two_coordinate_response() {
    let response = |a: f64, b: f64| (-3.0 * ((a - 0.3).powi(2) + (b - 0.6).powi(2))).exp() + a * b;
    let x = Array2::from_shape_fn((60, 2), |(i, j)| {
        ((i * (j + 3) + 1) as f64 * 0.618_033_988_75) % 1.0
    });
    let y = Array2::from_shape_fn((60, 1), |(i, _)| response(x[[i, 0]], x[[i, 1]]));
    let grid = Array2::from_shape_fn((400, 2), |(i, j)| {
        if j == 0 {
            (i / 20) as f64 / 19.0
        } else {
            (i % 20) as f64 / 19.0
        }
    });
    let truth = Array2::from_shape_fn((400, 1), |(i, _)| response(grid[[i, 0]], grid[[i, 1]]));
    let mut model = NeuralNetworkSurrogate::new(NeuralNetworkOptions::default());
    model.fit(x.view(), y.view()).unwrap();
    let prediction = model.predict(grid.view()).unwrap().mean;
    let rmse = ((&prediction - &truth).mapv(|e| e * e).sum() / 400.0).sqrt();
    assert!(rmse < 0.02, "{rmse}");
}

/// Return the validation fixture: 40 rows of `y = sin(3 x) + 0.3 e` on `x = linspace(0, 1, 40)`, with seeded
/// uniform noise `e` in `[-1, 1)`.
fn noisy_sine_rows() -> (Array2<f64>, Array2<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let x = Array2::from_shape_fn((40, 1), |(i, _)| i as f64 / 39.0);
    let y = x.mapv(|v| (3.0 * v).sin() + 0.3 * (2.0 * rng.random::<f64>() - 1.0));
    (x, y)
}

/// A cascade network with `validation_fraction = 0.25` holds out 10 sorted rows of 40, records one validation loss
/// per recorded iterate, and returns the parameters of the lowest validation loss: half the mean squared prediction
/// error over the held-out rows equals `best_validation_loss` (`rtol = 1e-10`; outputs are not standardized, so the
/// loss is in response units). The best iterate follows training (`best_validation_iteration > 0`). A patience stop
/// ends exactly `validation_patience` iterates after the best one, reports `ValidationPatience`, and counts as
/// converged. A second fit with the same seed draws the same division. The default fraction 0 reports no
/// validation evidence.
///
/// Regression: validation early stopping must return the best-validation network and report why it stopped.
#[test]
fn network_validation_division_returns_the_lowest_validation_loss() {
    let (x, y) = noisy_sine_rows();
    // The Glorot start without the least-squares output solve, as in the DesignOptPy cascade network: the
    // validation loss then falls over several steps before it rises, so the stop follows real training.
    let options = NeuralNetworkOptions {
        hidden_layer_sizes: vec![20],
        standardize_outputs: false,
        initialize_output_least_squares: false,
        validation_fraction: 0.25,
        validation_patience: 3,
        maximum_iterations: 2000,
        seed: 0,
        ..NeuralNetworkOptions::cascade_forward()
    };
    let mut model = NeuralNetworkSurrogate::cascade_forward(Some(options.clone()));
    model.fit(x.view(), y.view()).unwrap();
    let diagnostics = model.diagnostics.clone().unwrap();
    let rows = diagnostics.validation_rows.clone().unwrap();
    assert_eq!(rows.len(), 10);
    assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(rows.iter().all(|&row| row < 40));
    let losses = diagnostics.validation_losses.clone().unwrap();
    assert_eq!(losses.len(), diagnostics.iterations + 1);
    let best = diagnostics.best_validation_iteration.unwrap();
    let best_loss = diagnostics.best_validation_loss.unwrap();
    assert!(best > 0, "the best iterate is the start");
    assert_eq!(best_loss, losses[best]);
    assert!(
        losses
            .iter()
            .filter(|loss| loss.is_finite())
            .all(|&loss| best_loss <= loss)
    );
    let stopped = diagnostics.validation_stopped.unwrap();
    assert_eq!(
        stopped,
        diagnostics.termination == NeuralTrainingTermination::ValidationPatience
    );
    if stopped {
        assert_eq!(losses.len() - 1 - best, 3);
        assert!(diagnostics.converged);
    }
    let held_out = x.select(ndarray::Axis(0), &rows);
    let prediction = model.predict(held_out.view()).unwrap().mean;
    let residual = &prediction - &y.select(ndarray::Axis(0), &rows);
    let error = 0.5 * residual.mapv(|r| r * r).sum() / rows.len() as f64;
    assert!(
        (error - best_loss).abs() <= 1e-10 * best_loss,
        "{error} {best_loss}"
    );
    let mut again = NeuralNetworkSurrogate::cascade_forward(Some(options.clone()));
    again.fit(x.view(), y.view()).unwrap();
    assert_eq!(again.diagnostics.unwrap().validation_rows, Some(rows));

    let mut default = NeuralNetworkSurrogate::cascade_forward(Some(NeuralNetworkOptions {
        validation_fraction: 0.0,
        ..options
    }));
    default.fit(x.view(), y.view()).unwrap();
    let evidence = default.diagnostics.unwrap();
    assert!(evidence.validation_rows.is_none() && evidence.validation_losses.is_none());
    assert!(
        evidence.best_validation_iteration.is_none() && evidence.best_validation_loss.is_none()
    );
    assert!(evidence.validation_stopped.is_none());
}

/// Invalid validation settings and a division that leaves no training row return `InvalidInput` before training:
/// the fractions 1, -0.1, and NaN, the patience 0, and the fraction 0.8 on 2 accepted rows
/// (`max(1, floor(0.8 * 2 + 0.5)) = 2` held-out rows). The model stays unfitted.
///
/// Regression: a division without training rows must fail before any training work.
#[test]
fn network_validation_needs_a_training_row() {
    let x = array![[0.0], [1.0], [f64::NAN]];
    let y = array![[0.0], [1.0], [2.0]];
    for (fraction, patience) in [(1.0, 6), (-0.1, 6), (f64::NAN, 6), (0.25, 0), (0.8, 6)] {
        let mut model = NeuralNetworkSurrogate::cascade_forward(Some(NeuralNetworkOptions {
            validation_fraction: fraction,
            validation_patience: patience,
            ..NeuralNetworkOptions::cascade_forward()
        }));
        let result = model.fit(x.view(), y.view());
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{fraction} {patience}: {result:?}"
        );
        assert!(model.diagnostics.is_none());
        assert!(model.training_data().is_none());
    }
}
