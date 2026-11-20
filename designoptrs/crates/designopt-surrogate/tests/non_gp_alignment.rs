//! Small behavior regressions for post-split non-Gaussian surrogate contracts.

use designopt_core::{DeficitConversionPolicy, DeficitScoringPolicy, DesignBox};
use designopt_surrogate::*;
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::{cell::Cell, rc::Rc};

/// Roundoff matrix asymmetry uses both triangles; a genuine negative eigendirection remains invalid.
#[test]
fn generalized_weights_fit_the_accepted_symmetric_part() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[0.0], [1.0], [4.0]];
    let w = array![[1.0, 3e-13, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let symmetric = (&w + &w.t()) * 0.5;
    let mut model = LinearSurrogate::default();
    model.fit_generalized(x.view(), y.view(), w.view()).unwrap();
    let mut reference = LinearSurrogate::default();
    reference
        .fit_generalized(x.view(), y.view(), symmetric.view())
        .unwrap();
    assert!(
        model
            .predict(x.view())
            .unwrap()
            .mean
            .iter()
            .zip(reference.predict(x.view()).unwrap().mean.iter())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    assert!(
        model
            .fit_generalized(
                x.view(),
                y.view(),
                array![[1.0, 0.0, 0.0], [0.0, -5e-13, 0.0], [0.0, 0.0, 1.0]].view()
            )
            .is_err()
    );
}

/// Fit, query, and appended-row feature budgets apply before allocation; failed updates retain the previous fit.
#[test]
fn polynomial_byte_budgets_cover_fits_queries_and_updates() {
    let x = array![[0.0], [1.0]];
    let y = array![[1.0], [3.0]];
    let mut model = PolynomialSurrogate::new(PolynomialOptions {
        degree: 1,
        maximum_feature_bytes: 88,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let previous = model.predict(x.view()).unwrap();
    assert!(
        model
            .predict(array![[0.0], [1.0], [2.0]].view())
            .unwrap_err()
            .to_string()
            .contains("maximum_feature_bytes")
    );
    assert!(
        model
            .update(array![[2.0]].view(), array![[5.0]].view())
            .is_err()
    );
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    let mut constant = PolynomialSurrogate::new(PolynomialOptions {
        degree: 0,
        maximum_feature_bytes: 16,
        ..Default::default()
    });
    constant.fit(x.view(), y.view()).unwrap();
    assert!((constant.predict(array![[100.0]].view()).unwrap().mean[[0, 0]] - 2.0).abs() < 1e-12);
    constant.options.maximum_feature_bytes = 15;
    assert!(constant.fit(x.view(), y.view()).is_err());
}

/// Finite input overflow is reported at its owning feature or prediction boundary, with a scaling remedy.
#[test]
fn overflow_errors_name_the_owned_numerical_quantity() {
    let mut linear = LinearSurrogate::default();
    linear
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [2.0]].view())
        .unwrap();
    let message = linear
        .predict(array![[f64::MAX]].view())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("prediction mean is not finite")
            && message.contains("float64")
            && message.contains("scale")
    );
    let mut polynomial = PolynomialSurrogate::default();
    assert!(
        polynomial
            .fit(array![[0.0], [1e200]].view(), array![[0.0], [1.0]].view())
            .unwrap_err()
            .to_string()
            .contains("polynomial features overflow")
    );
}

/// Scaled roots keep extreme-unit RMSE and quality ratios even when MSE overflows or centered squares underflow.
#[test]
fn regression_metrics_preserve_large_and_tiny_units() {
    let large = regression_metrics(
        array![[1e200], [3e200]].view(),
        array![[1.5e200], [2.5e200]].view(),
        Some(array![1e308, 1e308].view()),
        None,
    )
    .unwrap();
    assert!((large.rmse[0] / 1e200 - 0.5).abs() < 1e-14);
    assert!(large.mse[0].is_infinite());
    assert!((large.r_squared[0] - 0.75).abs() < 1e-14);
    assert!((large.explained_variance[0] - 0.75).abs() < 1e-14);
    let tiny = array![[1e-200], [3e-200]];
    let exact = regression_metrics(tiny.view(), tiny.view(), None, None).unwrap();
    assert_eq!(exact.r_squared[0], 1.0);
    let message = regression_metrics(
        array![[1e308], [-1e308]].view(),
        array![[-1e308], [1e308]].view(),
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("residual y - p"));
}

/// Custom formulas require explicit initial parameters before any callback can run.
#[test]
fn nonlinear_custom_construction_requires_initial_parameters() {
    let calls = Rc::new(Cell::new(0));
    let observed = calls.clone();
    let response: NonlinearResponse = Rc::new(move |p, x| {
        observed.set(observed.get() + 1);
        Ok(x.column(0).mapv(|v| p[0] * v))
    });
    assert!(
        NonlinearSurrogate::with_response(NonlinearOptions::default(), response.clone(), None)
            .is_err()
    );
    assert_eq!(calls.get(), 0);
    let mut model = NonlinearSurrogate::with_response(
        NonlinearOptions {
            initial_parameters: NonlinearInitialParameters::Shared(vec![1.0]),
            ..Default::default()
        },
        response,
        None,
    )
    .unwrap();
    model
        .fit(array![[1.0], [2.0]].view(), array![[2.0], [4.0]].view())
        .unwrap();
    let previous = model.predict(array![[1.5]].view()).unwrap();
    model.options.initial_parameters = NonlinearInitialParameters::Automatic;
    assert!(
        model
            .fit(array![[1.0]].view(), array![[3.0]].view())
            .is_err()
    );
    assert_eq!(model.predict(array![[1.5]].view()).unwrap(), previous);
}

/// Read a JSON array of numbers as a vector.
fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Read a JSON array of equal-length number rows as a matrix, one row per entry.
fn matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value.as_array().unwrap().iter().map(numbers).collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

/// The response `f(p, x) = (p[0] * x[:, 0])**2` of the per-output start reference vector.
fn squared_scaled_response() -> NonlinearResponse {
    Rc::new(|p, x| Ok(x.column(0).mapv(|v| (p[0] * v).powi(2))))
}

/// Each output starts from its own vector, so the outputs reach the solutions in the basins of their starts.
/// Reference vector `G162-per-output-initial-parameters.json` (DesignOptPy): the shared start `[1.0]` fits
/// `[2.0]` and `[3.0]`; the per-output starts `[1.0]` and `[-1.0]` fit `[2.0]` and `[-3.0]`.
/// The tolerance is `1e-6` absolute on the fitted parameters and the training-row predictions.
///
/// Regression: every output must not start from the first vector of a per-output list.
#[test]
fn per_output_initial_parameters_start_each_output_fit() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G162-per-output-initial-parameters.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let x = matrix(&reference["design_samples"]);
    let y = matrix(&reference["measures"]);
    for case in reference["cases"].as_array().unwrap() {
        let starts = &case["initial_parameters"];
        let initial_parameters = match case["name"].as_str().unwrap() {
            "shared" => NonlinearInitialParameters::Shared(numbers(starts)),
            "per-output" => NonlinearInitialParameters::PerOutput(
                starts.as_array().unwrap().iter().map(numbers).collect(),
            ),
            other => panic!("unknown reference case {other}"),
        };
        let mut model = NonlinearSurrogate::with_response(
            NonlinearOptions {
                initial_parameters,
                ..Default::default()
            },
            squared_scaled_response(),
            None,
        )
        .unwrap();
        model.fit(x.view(), y.view()).unwrap();
        let expected = matrix(&case["fitted_parameters"]);
        for (output, parameters) in model.parameters().into_iter().enumerate() {
            let parameters = parameters.unwrap();
            assert_eq!(parameters.len(), expected.ncols());
            for (actual, wanted) in parameters.iter().zip(expected.row(output)) {
                assert!(
                    (actual - wanted).abs() <= 1e-6,
                    "{case}: {actual} != {wanted}"
                );
            }
        }
        let fallbacks: Vec<bool> = model.diagnostics.iter().map(|d| d.used_fallback).collect();
        let expected_fallbacks: Vec<bool> = case["used_fallback"]
            .as_array()
            .unwrap()
            .iter()
            .map(|flag| flag.as_bool().unwrap())
            .collect();
        assert_eq!(fallbacks, expected_fallbacks);
        let predictions = model.predict(x.view()).unwrap().mean;
        let expected_predictions = matrix(&case["predictions"]);
        assert!(
            predictions
                .iter()
                .zip(expected_predictions.iter())
                .all(|(actual, wanted)| (actual - wanted).abs() <= 1e-6)
        );
    }
}

/// A per-output start list must hold one vector per output column. Two vectors for three outputs fail as an
/// input error, and the response callback is never called.
///
/// Regression: a count mismatch must fail before any model call.
#[test]
fn per_output_initial_parameters_must_match_the_output_count() {
    let calls = Rc::new(Cell::new(0));
    let observed = calls.clone();
    let response: NonlinearResponse = Rc::new(move |p, x| {
        observed.set(observed.get() + 1);
        Ok(x.column(0).mapv(|v| p[0] * v))
    });
    let mut model = NonlinearSurrogate::with_response(
        NonlinearOptions {
            initial_parameters: NonlinearInitialParameters::PerOutput(vec![vec![1.0], vec![2.0]]),
            ..Default::default()
        },
        response,
        None,
    )
    .unwrap();
    let x = array![[1.0], [2.0]];
    let y = array![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]];
    assert!(matches!(
        model.fit(x.view(), y.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert_eq!(calls.get(), 0);
}

/// Endpoint ranks include the middle half-away tie; one check chooses the first rank. Region width fails before evaluation.
#[test]
fn uncertainty_calibration_uses_rounded_endpoint_ranks() {
    let mut model = LinearSurrogate::default();
    model
        .fit(array![[-1.0], [1.0]].view(), array![[-1.0], [1.0]].view())
        .unwrap();
    let bounds = DesignBox::new(array![2.0], array![3.0]).unwrap();
    for (budget, expected) in [(3, vec![0, 3, 5]), (1, vec![0])] {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let result = find_uncertainty_score(
            &model,
            |x| Ok(x.to_owned()),
            &bounds,
            &DeficitConversionPolicy::default(),
            &DeficitScoringPolicy::default(),
            &UncertaintyScoreSearchOptions {
                candidate_count: 6,
                evaluation_budget: Some(budget),
                ..Default::default()
            },
            &mut rng,
        )
        .unwrap();
        let checked: Vec<usize> = result
            .evaluated_label
            .iter()
            .enumerate()
            .filter_map(|(i, label)| label.is_some().then_some(i))
            .collect();
        assert_eq!(checked, expected);
        assert_eq!(result.sampling_box.lower(), bounds.lower());
        assert!(
            result
                .candidate_designs
                .iter()
                .all(|&v| (2.0..=3.0).contains(&v))
        );
    }
    let calls = Cell::new(0);
    let wrong = DesignBox::new(array![2.0, 2.0], array![3.0, 3.0]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let result = find_uncertainty_score(
        &model,
        |x| {
            calls.set(calls.get() + x.nrows());
            Ok(Array2::zeros((x.nrows(), 1)))
        },
        &wrong,
        &DeficitConversionPolicy::default(),
        &DeficitScoringPolicy::default(),
        &UncertaintyScoreSearchOptions::default(),
        &mut rng,
    );
    assert!(result.is_err());
    assert_eq!(calls.get(), 0);
}
