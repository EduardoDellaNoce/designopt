//! Behavior checks of Gaussian processes with custom covariance and trend callbacks and callback candidates.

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

/// Read a JSON array of equal-length number rows as a matrix, one row per entry.
fn json_matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|entry| entry.as_f64().unwrap())
                .collect()
        })
        .collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

/// Read the reference vector of the per-output callback kernel selection.
fn kernel_candidate_reference() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G166-custom-kernel-candidates.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return the squared-exponential correlation `exp(-0.5 * sum(((a - b) / l)**2))` with unit signal scale.
fn unit_squared_exponential(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array2<f64>> {
    Ok(Array2::from_shape_fn(
        (left.nrows(), right.nrows()),
        |(i, j)| {
            let squared: f64 = (0..scales.len())
                .map(|k| ((left[[i, k]] - right[[j, k]]) / scales[k]).powi(2))
                .sum();
            (-0.5 * squared).exp()
        },
    ))
}

/// Return the linear covariance `1 + sum(a * b / l**2)`.
fn scaled_linear(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array2<f64>> {
    Ok(Array2::from_shape_fn(
        (left.nrows(), right.nrows()),
        |(i, j)| {
            1.0 + (0..scales.len())
                .map(|k| left[[i, k]] * right[[j, k]] / scales[k].powi(2))
                .sum::<f64>()
        },
    ))
}

/// Return the fixed-hyperparameter options of the callback-candidate fixtures: constant basis, length scale 0.5,
/// noise deviation 1e-3, five folds, and standardized designs. The options keep their built-in kernel candidates,
/// which a candidate list of the surrogate must replace.
fn fixed_candidate_options() -> GaussianProcessOptions {
    GaussianProcessOptions {
        basis: GaussianBasis::Constant,
        basis_candidates: None,
        optimize_hyperparameters: false,
        length_scales: vec![0.5],
        noise_standard_deviation: Some(1e-3),
        model_selection_folds: 5,
        standardize: true,
        ..Default::default()
    }
}

/// Return the callback name of a component provenance, or panic for a built-in component.
fn callback_name(provenance: &GaussianComponentProvenance) -> &str {
    match provenance {
        GaussianComponentProvenance::NativeCallback { name } => name,
        other => panic!("expected a callback, found {other:?}"),
    }
}

/// Each output scores two named covariance callbacks and keeps its own winner: the squared-exponential callback for
/// the sine output and the linear callback for the line. Reference vector `G166-custom-kernel-candidates.json`
/// (DesignOptPy). Names compare exactly. Scores compare with relative tolerance 1e-6, and the near-zero linear score
/// with absolute tolerance 1e-10. Training-row predictions compare with relative tolerance 1e-8 and absolute
/// tolerance 1e-12, because some predictions of output 0 lie near zero.
///
/// Regression: several custom kernels must compete per output instead of collapsing to one.
#[test]
fn each_output_selects_its_own_custom_kernel_candidate() {
    let reference = kernel_candidate_reference();
    let x = json_matrix(&reference["design_samples"]);
    let y = json_matrix(&reference["measures"]);
    let mut model = GaussianProcessSurrogate::new(fixed_candidate_options())
        .with_kernel_candidates(vec![
            GaussianKernelCandidate::callback(
                "squared-exponential-callback",
                unit_squared_exponential,
            ),
            GaussianKernelCandidate::callback("linear-callback", scaled_linear),
        ])
        .unwrap();
    model.fit(x.view(), y.view()).unwrap();
    let diagnostics = model.diagnostics.as_ref().unwrap();
    let fitted = model.fitted_provenance().unwrap();
    for (output, expected) in reference["outputs"].as_array().unwrap().iter().enumerate() {
        let actual = &diagnostics.outputs[output];
        let selected = expected["selected_kernel"].as_str().unwrap();
        assert_eq!(callback_name(&actual.selected_kernel), selected);
        assert_eq!(callback_name(&fitted[output].covariance), selected);
        assert_eq!(expected["selected_basis"], "constant");
        assert_eq!(
            actual.selected_basis,
            GaussianComponentProvenance::BuiltinTrend(GaussianBasis::Constant)
        );
        let scores = expected["scores"].as_array().unwrap();
        assert_eq!(actual.model_selection_scores.len(), scores.len());
        for (score, wanted) in actual.model_selection_scores.iter().zip(scores) {
            assert_eq!(
                callback_name(&score.kernel),
                wanted["kernel"].as_str().unwrap()
            );
            let loss = wanted["loss"].as_f64().unwrap();
            assert!(
                (score.loss - loss).abs() <= 1e-10_f64.max(1e-6 * loss.abs()),
                "output {output}: {} != {loss}",
                score.loss
            );
        }
    }
    let predictions = model.predict(x.view()).unwrap().mean;
    let expected = json_matrix(&reference["predictions"]);
    for (actual, wanted) in predictions.iter().zip(expected.iter()) {
        assert!(
            (actual - wanted).abs() <= 1e-12 + 1e-8 * wanted.abs(),
            "{actual} != {wanted}"
        );
    }
}

/// A built-in kernel and a callback with the same formula tie, so the first entry of the list wins, whatever its
/// kind. The built-in kernel multiplies its correlation by the signal variance, so the signal deviation is 1.
///
/// Regression: the tie rule must follow the caller's list order across kinds.
#[test]
fn kernel_candidates_mix_builtin_and_callback_entries_in_list_order() {
    let reference = kernel_candidate_reference();
    let x = json_matrix(&reference["design_samples"]);
    let y = json_matrix(&reference["measures"]);
    let fit = |candidates: Vec<GaussianKernelCandidate>| {
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            signal_standard_deviation: Some(1.0),
            ..fixed_candidate_options()
        })
        .with_kernel_candidates(candidates)
        .unwrap();
        model.fit(x.view(), y.view()).unwrap();
        model.diagnostics.unwrap().outputs
    };
    let builtin = || GaussianKernelCandidate::Builtin(GaussianKernel::SquaredExponential);
    let callback = || GaussianKernelCandidate::callback("same-kernel", unit_squared_exponential);
    let builtin_first = fit(vec![builtin(), callback()]);
    let callback_first = fit(vec![callback(), builtin()]);
    for output in &builtin_first {
        let scores = &output.model_selection_scores;
        assert!((scores[0].loss - scores[1].loss).abs() <= 1e-12);
        assert_eq!(
            output.selected_kernel,
            GaussianComponentProvenance::BuiltinCovariance(GaussianKernel::SquaredExponential)
        );
    }
    for output in &callback_first {
        assert_eq!(callback_name(&output.selected_kernel), "same-kernel");
    }
}

/// An empty candidate list, an empty callback name, and a repeated callback name are input errors of the builders.
///
/// Regression: the search identifies a callback by its name, so a missing or repeated name must fail before a fit.
#[test]
fn kernel_candidate_callback_names_must_be_unique() {
    let model = || GaussianProcessSurrogate::new(fixed_candidate_options());
    let named = |name: &str| GaussianKernelCandidate::callback(name, unit_squared_exponential);
    for candidates in [
        vec![],
        vec![named(" ")],
        vec![
            named("kernel"),
            GaussianKernelCandidate::Builtin(GaussianKernel::Matern52),
            named("kernel"),
        ],
    ] {
        assert!(matches!(
            model().with_kernel_candidates(candidates),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let trend = |x: ArrayView2<'_, f64>| Ok(Array2::ones((x.nrows(), 1)));
    assert!(matches!(
        model().with_basis_candidates(vec![
            GaussianBasisCandidate::callback("trend", trend),
            GaussianBasisCandidate::callback("trend", trend),
        ]),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// With a family search every second update, the first append update keeps each output's selected callback
/// kernel, fits it again, and predicts with it.
///
/// Regression: the refit policy must keep a selected callback.
#[test]
fn append_update_reuses_a_selected_callback_kernel() {
    let reference = kernel_candidate_reference();
    let x = json_matrix(&reference["design_samples"]);
    let y = json_matrix(&reference["measures"]);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        refit_policy: GaussianRefitPolicy {
            family_search_interval: 2,
            warm_start: false,
        },
        ..fixed_candidate_options()
    })
    .with_kernel_candidates(vec![
        GaussianKernelCandidate::callback("squared-exponential-callback", unit_squared_exponential),
        GaussianKernelCandidate::callback("linear-callback", scaled_linear),
    ])
    .unwrap();
    model.fit(x.view(), y.view()).unwrap();
    let selected: Vec<GaussianComponentProvenance> = model
        .diagnostics
        .as_ref()
        .unwrap()
        .outputs
        .iter()
        .map(|output| output.selected_kernel.clone())
        .collect();
    let new_x = array![[0.5]];
    let new_y = array![[0.0, 2.0]];
    model.update(new_x.view(), new_y.view()).unwrap();
    let outputs = &model.diagnostics.as_ref().unwrap().outputs;
    let fitted = model.fitted_provenance().unwrap();
    for ((output, provenance), kernel) in outputs.iter().zip(&fitted).zip(&selected) {
        assert!(output.reused_family);
        assert!(output.model_selection_scores.is_empty());
        assert_eq!(&output.selected_kernel, kernel);
        assert_eq!(&provenance.covariance, kernel);
    }
    assert_eq!(
        selected.iter().map(callback_name).collect::<Vec<_>>(),
        ["squared-exponential-callback", "linear-callback"]
    );
    assert!(model.predict(new_x.view()).is_ok());
}
