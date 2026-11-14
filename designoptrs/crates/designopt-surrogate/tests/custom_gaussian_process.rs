use designopt_surrogate::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use std::cell::Cell;
use std::rc::Rc;

/// Return finite nonstationary covariance for aligned rows with positive scales. The diagonal is `4 + x²`.
fn nonstationary(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array2<f64>> {
    Ok(Array2::from_shape_fn(
        (left.nrows(), right.nrows()),
        |(i, j)| {
            let a = left[[i, 0]];
            let b = right[[j, 0]];
            (4.0 + a * a).sqrt()
                * (4.0 + b * b).sqrt()
                * (-0.5 * ((a - b) / scales[0]).powi(2)).exp()
        },
    ))
}

/// Custom self-diagonals control latent variance, and original-unit observation noise adds response variance.
#[test]
fn custom_covariance_uses_its_diagonal_and_retains_response_noise() {
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        noise_standard_deviation: Some((0.25_f64).sqrt().max(1e-3)),
        optimize_hyperparameters: false,
        ..Default::default()
    })
    .with_covariance("nonstationary amplitude", nonstationary)
    .unwrap();
    model
        .fit(array![[0.0], [1.0]].view(), array![[0.0], [0.0]].view())
        .unwrap();
    let query = array![[20.0]];
    let latent = model.predict_latent(query.view()).unwrap();
    let response = model
        .predict_with_uncertainty(query.view(), UncertaintyKind::Response)
        .unwrap();
    assert!((latent.standard_deviation.unwrap()[[0, 0]].powi(2) - 404.0).abs() < 1e-10);
    assert!((response.standard_deviation.unwrap()[[0, 0]].powi(2) - 404.25).abs() < 1e-10);
    assert!(!model.fitted_provenance().unwrap()[0].callbacks_serializable);
}

/// Prediction with `covariance_callback_rows = 4` sends 10 query rows in three cross calls and three prior calls,
/// instead of 20 one-row calls, and returns the same means and deviations for a row-independent callback.
/// A mean-only request makes only the three cross calls. Protects the default one-row protocol, the block
/// sizes, and the bit equality of the blocked path.
#[test]
fn blocked_covariance_callbacks_keep_predictions_of_a_row_independent_kernel() {
    let fitted = |rows: usize| {
        let calls = Rc::new(Cell::new(0));
        let counter = calls.clone();
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            kernel_candidates: None,
            basis_candidates: None,
            optimize_hyperparameters: false,
            covariance_callback_rows: rows,
            ..Default::default()
        })
        .with_covariance(
            "counted nonstationary",
            move |left: ArrayView2<'_, f64>,
                  right: ArrayView2<'_, f64>,
                  scales: ArrayView1<'_, f64>| {
                counter.set(counter.get() + 1);
                nonstationary(left, right, scales)
            },
        )
        .unwrap();
        let x = Array2::from_shape_fn((6, 1), |(i, _)| i as f64 / 5.0);
        let y = x.mapv(|v| (4.0 * v).sin());
        model.fit(x.view(), y.view()).unwrap();
        calls.set(0);
        (model, calls)
    };
    let query = Array2::from_shape_fn((10, 1), |(i, _)| 0.05 + i as f64 / 10.0);
    let (single, single_calls) = fitted(1);
    let (blocked, blocked_calls) = fitted(4);
    let expected = single.predict(query.view()).unwrap();
    assert_eq!(single_calls.get(), 20);
    assert_eq!(blocked.predict(query.view()).unwrap(), expected);
    assert_eq!(blocked_calls.get(), 6);
    blocked_calls.set(0);
    assert_eq!(blocked.predict_mean(query.view()).unwrap(), expected.mean);
    assert_eq!(blocked_calls.get(), 3);
}

#[test]
fn custom_trend_uses_standardized_coordinates_and_skips_empty_predictions() {
    let calls = Rc::new(Cell::new(0));
    let callback_calls = calls.clone();
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        optimize_hyperparameters: false,
        ..Default::default()
    })
    .with_trend("quadratic mean", move |x: ArrayView2<'_, f64>| {
        callback_calls.set(callback_calls.get() + 1);
        assert!(x.iter().all(|v| v.abs() < 2.0));
        Ok(Array2::from_shape_fn((x.nrows(), 3), |(i, j)| {
            x[[i, 0]].powi(j as i32)
        }))
    })
    .unwrap();
    let x = array![[10.0], [12.0], [14.0], [16.0]];
    let y = x.mapv(|v| v * v + 2.0);
    model.fit(x.view(), y.view()).unwrap();
    let prediction = model.predict(x.view()).unwrap();
    assert!(
        prediction
            .mean
            .iter()
            .zip(y.iter())
            .all(|(a, b)| (a - b).abs() < 1e-9)
    );
    let before = calls.get();
    assert_eq!(
        model
            .predict(Array2::zeros((0, 1)).view())
            .unwrap()
            .mean
            .dim(),
        (0, 1)
    );
    assert_eq!(
        model.predict_selected(x.view(), &[]).unwrap().mean.dim(),
        (4, 0)
    );
    assert_eq!(calls.get(), before);
}

#[test]
fn callback_failures_preserve_last_fit_and_only_numerical_errors_recover() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[0.0], [1.0], [4.0]];
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        fit_failure_action: FitFailureAction::Fallback,
        optimize_hyperparameters: false,
        fallback_options: GaussianFallbackOptions {
            optimize_hyperparameters: false,
            ..Default::default()
        },
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let previous = model.predict(x.view()).unwrap();
    model = model
        .with_covariance(
            "bad dimensions",
            |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(Array2::zeros((1, 2)))
            },
        )
        .unwrap();
    assert!(matches!(
        model.fit(x.view(), y.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    assert!(!model.diagnostics.as_ref().unwrap().outputs[0].used_fallback);
    model = model
        .with_covariance(
            "external failure",
            |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Err(DesignOptError::Evaluation("callback failed".into()))
            },
        )
        .unwrap();
    model.options.optimize_hyperparameters = true;
    assert!(matches!(
        model.fit(x.view(), y.view()),
        Err(DesignOptError::Evaluation(_))
    ));
    assert_eq!(model.predict(x.view()).unwrap(), previous);
    model = model
        .with_covariance(
            "numerical failure",
            |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Err(DesignOptError::Numerical("singular covariance".into()))
            },
        )
        .unwrap();
    model.options.optimize_hyperparameters = false;
    model.fit(x.view(), y.view()).unwrap();
    assert!(model.diagnostics.as_ref().unwrap().outputs[0].used_fallback);
    assert!(matches!(
        model.fitted_provenance().unwrap()[0].covariance,
        GaussianComponentProvenance::BuiltinCovariance(GaussianKernel::SquaredExponential)
    ));
    assert!(matches!(
        model.configured_provenance().covariance,
        GaussianComponentProvenance::NativeCallback { .. }
    ));
}

#[test]
fn malformed_self_covariance_and_changing_trend_width_are_errors() {
    let x = array![[0.0], [1.0]];
    let y = array![[0.0], [1.0]];
    for matrix in [
        array![[1.0, 2.0], [0.0, 1.0]],
        array![[-1.0, 0.0], [0.0, 1.0]],
        array![[f64::NAN, 0.0], [0.0, 1.0]],
    ] {
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            kernel_candidates: None,
            basis_candidates: None,
            optimize_hyperparameters: false,
            ..Default::default()
        })
        .with_covariance(
            "malformed",
            move |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(matrix.clone())
            },
        )
        .unwrap();
        assert!(matches!(
            model.fit(x.view(), y.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let width = Rc::new(Cell::new(1));
    let callback_width = width.clone();
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        optimize_hyperparameters: false,
        ..Default::default()
    })
    .with_trend("mutable width", move |x: ArrayView2<'_, f64>| {
        Ok(Array2::ones((x.nrows(), callback_width.get())))
    })
    .unwrap();
    model.fit(x.view(), y.view()).unwrap();
    width.set(2);
    assert!(matches!(
        model.predict(x.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    // Finite entries alone do not establish positive semidefiniteness. Large scales must not hide a negative posterior variance.
    let mut indefinite = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        noise_standard_deviation: Some((0.0_f64).sqrt().max(1e-3)),
        optimize_hyperparameters: false,
        ..Default::default()
    })
    .with_covariance(
        "indefinite at query",
        |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
            Ok(Array2::from_shape_fn(
                (left.nrows(), right.nrows()),
                |(i, j)| match (left[[i, 0]] == 0.0, right[[j, 0]] == 0.0) {
                    (true, true) => 1.0,
                    (false, false) => 1e308,
                    _ => 1.3e154,
                },
            ))
        },
    )
    .unwrap();
    indefinite
        .fit(array![[0.0]].view(), array![[0.0]].view())
        .unwrap();
    assert!(matches!(
        indefinite.predict(array![[1.0]].view()),
        Err(DesignOptError::Numerical(_))
    ));
}
