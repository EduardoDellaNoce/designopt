//! Native Gaussian-process covariance optimizers expose real logarithmic controls, failure policy, and objective evidence.

use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

/// Instrumented starts receive enabled logarithmic coordinates and the driver selects the lowest recomputed likelihood.
#[test]
fn custom_covariance_optimizer_uses_unconstrained_parameters_and_actual_likelihood_evidence() {
    let outcomes = Rc::new(RefCell::new(Vec::new()));
    let observed = Rc::clone(&outcomes);
    let optimizer = move |problem: &mut GaussianCovarianceProblem<'_>| {
        assert_eq!(
            problem.coordinates,
            &[
                GaussianLogParameter::LengthScale { coordinate: 0 },
                GaussianLogParameter::NoiseStandardDeviationOffset
            ]
        );
        assert_eq!(problem.start_count, 3);
        assert_eq!(problem.initial.len(), 2);
        let (scale, noise): (f64, f64) =
            [(0.2, 0.02), (0.8, 0.005), (2.0, 0.1)][problem.start_index];
        let parameters = array![
            scale.ln(),
            (noise - problem.noise_standard_deviation_lower_bound).ln()
        ];
        let value = problem.objective.evaluate(parameters.view())?;
        assert!(value.is_finite());
        let initial = problem.initial.to_owned();
        assert!(problem.objective.evaluate(initial.view())?.is_finite());
        observed
            .borrow_mut()
            .push((problem.start_index, scale, noise, value));
        let mut solution = GaussianCovarianceSolution::converged(parameters);
        // Deliberately reverse reported ranking. Accepted likelihood must come from native recomputation.
        solution.reported_objective = Some(-value);
        solution.reported_objective_calls = Some(999);
        Ok(solution)
    };
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        basis: GaussianBasis::Zero,
        optimizer_starts: 3,
        optimize_signal: false,
        retain_history: true,
        fit_failure_action: FitFailureAction::Error,
        ..Default::default()
    })
    .with_covariance_optimizer("instrumented candidates", optimizer)
    .unwrap();
    let samples = array![[-1.0], [-0.5], [0.0], [0.5], [1.0]];
    let measures = array![[0.0], [1.0], [-1.0], [1.0], [0.0]];
    model.fit(samples.view(), measures.view()).unwrap();
    let outcomes = outcomes.borrow();
    let best = outcomes
        .iter()
        .min_by(|left, right| left.3.total_cmp(&right.3))
        .unwrap();
    let worst = outcomes
        .iter()
        .max_by(|left, right| left.3.total_cmp(&right.3))
        .unwrap();
    assert!(worst.3 - best.3 > 1e-3);
    assert!((model.fitted_length_scales().unwrap()[[0, 0]] - best.1).abs() < 1e-12);
    assert!((model.fitted_noise_standard_deviation().unwrap()[0] - best.2).abs() < 1e-12);
    let diagnostics = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(
        diagnostics.search_termination,
        HyperparameterTermination::OptimizerConverged
    );
    let evidence = diagnostics.covariance_optimizer.as_ref().unwrap();
    assert_eq!(
        (
            evidence.actual_optimizer_calls,
            evidence.actual_objective_calls,
            evidence.validated_candidates
        ),
        (3, 6, 3)
    );
    assert_eq!(evidence.accepted_start, Some(best.0));
    assert_eq!(diagnostics.likelihood_evaluations, 9);
    assert!((diagnostics.negative_log_marginal_likelihood - best.3).abs() < 1e-12);
    assert!(
        evidence
            .trials
            .iter()
            .all(|trial| trial.actual_objective_calls == 2
                && trial.solution.reported_objective_calls == Some(999))
    );
    assert!(!model.fitted_provenance().unwrap()[0].callbacks_serializable);
    let query = array![[0.25]];
    let response = model
        .predict_with_uncertainty(query.view(), UncertaintyKind::Response)
        .unwrap()
        .standard_deviation
        .unwrap()[[0, 0]];
    let latent = model
        .predict_latent(query.view())
        .unwrap()
        .standard_deviation
        .unwrap()[[0, 0]];
    assert!((response * response - latent * latent - best.2 * best.2).abs() < 1e-12);
}

/// Reported nonconvergence follows the configured recovery policy; returned callback errors preserve their type and the previous fit.
#[test]
fn optimizer_nonconvergence_and_callback_errors_have_distinct_recovery_semantics() {
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        optimizer_starts: 2,
        fallback_options: GaussianFallbackOptions {
            optimize_hyperparameters: false,
            ..Default::default()
        },
        ..Default::default()
    })
    .with_covariance_optimizer(
        "nonconverged",
        move |_: &mut GaussianCovarianceProblem<'_>| {
            observed.set(observed.get() + 1);
            Ok(GaussianCovarianceSolution::nonconverged("iteration limit"))
        },
    )
    .unwrap();
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[0.0], [1.0], [4.0]];
    model.fit(x.view(), y.view()).unwrap();
    let previous = model.predict(x.view()).unwrap();
    let diagnostics = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert!(diagnostics.used_fallback);
    assert_eq!(
        diagnostics.primary_search_termination,
        Some(HyperparameterTermination::OptimizerNonconvergence)
    );
    assert_eq!(
        diagnostics.search_termination,
        HyperparameterTermination::Fixed
    );
    assert_eq!((calls.get(), diagnostics.likelihood_evaluations), (2, 1));
    assert_eq!(
        diagnostics
            .primary_covariance_optimizer
            .as_ref()
            .unwrap()
            .accepted_start,
        None
    );
    model.options.fit_failure_action = FitFailureAction::Error;
    assert!(
        matches!(model.fit(x.view(), y.view()), Err(DesignOptError::Numerical(message)) if message.contains("did not converge"))
    );
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    for numerical in [false, true] {
        model.options.fit_failure_action = FitFailureAction::Fallback;
        model = model
            .with_covariance_optimizer(
                "provider error",
                move |_: &mut GaussianCovarianceProblem<'_>| -> Result<GaussianCovarianceSolution> {
                    Err(if numerical {
                        DesignOptError::Numerical("provider failed".into())
                    } else {
                        DesignOptError::InvalidInput("provider failed".into())
                    })
                },
            )
            .unwrap();
        let error = model.fit(x.view(), y.view()).unwrap_err();
        assert!(if numerical {
            matches!(error, DesignOptError::Numerical(message) if message == "provider failed")
        } else {
            matches!(error, DesignOptError::InvalidInput(message) if message == "provider failed")
        });
        assert_eq!(model.predict(x.view()).unwrap(), previous);
        assert_eq!(
            model.diagnostics.as_ref().unwrap().outputs[0].likelihood_evaluations,
            1
        );
    }
}

/// Disabled noise keeps its configured value; fixed hyperparameters do not call the optimizer. Malformed accepted vectors fail explicitly.
#[test]
fn optimizer_coordinate_controls_and_invalid_result_contracts_are_checked() {
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        optimize_noise: false,
        optimize_signal: false,
        noise_standard_deviation: Some(0.15),
        optimizer_starts: 1,
        ..Default::default()
    })
    .with_covariance_optimizer(
        "length only",
        |problem: &mut GaussianCovarianceProblem<'_>| {
            assert_eq!(
                problem.coordinates,
                &[GaussianLogParameter::LengthScale { coordinate: 0 }]
            );
            let parameters = array![0.7_f64.ln()];
            problem.objective.evaluate(parameters.view())?;
            Ok(GaussianCovarianceSolution::converged(parameters))
        },
    )
    .unwrap();
    let x = array![[0.0], [1.0]];
    let y = array![[0.0], [1.0]];
    model.fit(x.view(), y.view()).unwrap();
    assert_eq!(model.fitted_noise_standard_deviation().unwrap()[0], 0.15);
    let previous = model.predict(x.view()).unwrap();
    model = model
        .with_covariance_optimizer(
            "invalid vector",
            |problem: &mut GaussianCovarianceProblem<'_>| {
                Ok(GaussianCovarianceSolution::converged(Array1::from_elem(
                    problem.initial.len(),
                    f64::NAN,
                )))
            },
        )
        .unwrap();
    assert!(matches!(
        model.fit(x.view(), y.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    model.options.optimize_hyperparameters = false;
    model = model
        .with_covariance_optimizer(
            "must remain unused",
            |_: &mut GaussianCovarianceProblem<'_>| -> Result<GaussianCovarianceSolution> {
                panic!("fixed settings must not invoke optimizer")
            },
        )
        .unwrap();
    model.fit(x.view(), y.view()).unwrap();
    assert!(
        model.diagnostics.as_ref().unwrap().outputs[0]
            .covariance_optimizer
            .is_none()
    );
    assert_eq!(
        model.fitted_provenance().unwrap()[0].covariance_optimizer,
        GaussianOptimizerProvenance::Fixed
    );
}

/// A numerical likelihood rejection is positive infinity to the optimizer and remains numerical fallback evidence.
#[test]
fn converged_singular_candidates_trigger_numerical_recovery_evidence() {
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        noise_standard_deviation: Some(0.1),
        fallback_options: GaussianFallbackOptions {
            optimize_hyperparameters: false,
            ..Default::default()
        },
        optimize_noise: false,
        optimize_signal: false,
        optimizer_starts: 1,
        ..Default::default()
    })
    .with_covariance(
        "indefinite covariance",
        |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
            Ok(Array2::from_shape_fn(
                (left.nrows(), right.nrows()),
                |(i, j)| if i == j { 1.0 } else { 2.0 },
            ))
        },
    )
    .unwrap()
    .with_covariance_optimizer(
        "reports convergence",
        |problem: &mut GaussianCovarianceProblem<'_>| {
            let parameters = problem.initial.to_owned();
            assert_eq!(
                problem.objective.evaluate(parameters.view())?,
                f64::INFINITY
            );
            Ok(GaussianCovarianceSolution::converged(parameters))
        },
    )
    .unwrap();
    model
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [1.0]].view())
        .unwrap();
    let diagnostics = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert!(diagnostics.used_fallback);
    assert_eq!(
        diagnostics.primary_search_termination,
        Some(HyperparameterTermination::NumericalFailure)
    );
    let evidence = diagnostics.primary_covariance_optimizer.as_ref().unwrap();
    assert_eq!(
        (
            evidence.actual_objective_calls,
            evidence.validated_candidates
        ),
        (1, 1)
    );
    assert!(evidence.trials[0].numerical_rejection.is_some());
    assert!(evidence.trials[0].recomputed_objective.is_none());
}
