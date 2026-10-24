//! Gaussian prediction behavior for public native interfaces.
//! Finite arrays store one design or response per row. No test asserts elapsed time.

use designopt_surrogate::{
    DesignOptError, GaussianBasis, GaussianKernel, GaussianProcessOptions,
    GaussianProcessSurrogate, OptimizationDirection, PredictionModel, ResponseLimits,
    TrainableModel, UncertaintyKind, expected_improvement, gaussian_misclassification_acquisition,
    maximum_uncertainty,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, array};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

/// Check means and latent/response variances against the one-observation conditioning formula.
/// Strided 130-by-1 queries include training coordinates, nearby coordinates, and repeated block-boundary rows.
#[test]
fn strided_multi_output_predictions_keep_training_variance_and_observation_noise() {
    let noise = 0.25;
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        basis: GaussianBasis::Zero,
        standardize: false,
        noise_standard_deviation: Some(f64::sqrt(noise)),
        length_scales: vec![0.8],
        optimize_hyperparameters: false,
        optimize_noise: false,
        ..Default::default()
    });
    model
        .fit(array![[0.0]].view(), array![[2.0, -3.0]].view())
        .unwrap();
    let mut storage =
        Array2::from_shape_fn((260, 2), |(row, _)| ((row / 2) % 65) as f64 * 0.05 - 1.6);
    storage[[0, 0]] = 0.0;
    storage[[2, 0]] = 1e-12;
    storage[[128, 0]] = 0.0;
    storage[[258, 0]] = 0.0;
    let selected_rows = storage.slice_axis(Axis(0), Slice::new(0, None, 2));
    let queries = selected_rows.slice_axis(Axis(1), Slice::new(0, None, 2));
    let latent = model
        .predict_with_uncertainty(queries, UncertaintyKind::Latent)
        .unwrap();
    let response = model
        .predict_with_uncertainty(queries, UncertaintyKind::Response)
        .unwrap();
    assert_eq!(latent.mean.dim(), (130, 2));
    assert_eq!(latent.mean, response.mean);
    assert_eq!(latent.uncertainty_kind, Some(UncertaintyKind::Latent));
    assert_eq!(response.uncertainty_kind, Some(UncertaintyKind::Response));
    let latent_deviation = latent.standard_deviation.as_ref().unwrap();
    let response_deviation = response.standard_deviation.as_ref().unwrap();
    for row in 0..queries.nrows() {
        let covariance = (-0.5 * (queries[[row, 0]] / 0.8).powi(2)).exp();
        let expected_variance = 1.0 - covariance * covariance / (1.0 + noise);
        for (output, observed) in [2.0, -3.0].into_iter().enumerate() {
            assert!(
                (latent.mean[[row, output]] - covariance * observed / (1.0 + noise)).abs() < 1e-12
            );
            assert!((latent_deviation[[row, output]].powi(2) - expected_variance).abs() < 1e-12);
            assert!(
                (response_deviation[[row, output]].powi(2) - expected_variance - noise).abs()
                    < 1e-12
            );
        }
    }
    let selected = model.predict_selected(queries, &[1, 0, 1]).unwrap();
    assert_eq!(selected.mean.column(0), response.mean.column(1));
    assert_eq!(selected.mean.column(1), response.mean.column(0));
    assert_eq!(selected.mean.column(2), response.mean.column(1));
    // A public native kernel callback keeps the established scalar conditioning formula as an exact reference.
    let mut scalar_reference = GaussianProcessSurrogate::new(model.options.clone())
        .with_covariance(
            "checked scalar covariance",
            |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, scales: ArrayView1<'_, f64>| {
                Ok(Array2::from_shape_fn(
                    (left.nrows(), right.nrows()),
                    |(i, j)| {
                        GaussianKernel::SquaredExponential
                            .covariance(left.row(i), right.row(j), scales, 1.0)
                            .unwrap()
                    },
                ))
            },
        )
        .unwrap();
    scalar_reference
        .fit(array![[0.0]].view(), array![[2.0, -3.0]].view())
        .unwrap();
    for rows in [1, 4, 15] {
        let batch = queries.slice_axis(Axis(0), Slice::from(..rows));
        assert_eq!(
            model.predict(batch).unwrap(),
            scalar_reference.predict(batch).unwrap()
        );
    }
}

/// Keep the public custom-callback sequence and failure identity for finite two-coordinate queries.
/// Zero-row predictions and zero-output selections must call neither custom component.
#[test]
fn custom_prediction_callbacks_keep_row_shapes_order_and_errors() {
    let trace = Rc::new(RefCell::new(Vec::new()));
    let fail = Rc::new(Cell::new(false));
    let trend_trace = trace.clone();
    let covariance_trace = trace.clone();
    let callback_failure = fail.clone();
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        noise_standard_deviation: Some((0.01_f64).sqrt().max(1e-3)),
        optimize_hyperparameters: false,
        ..Default::default()
    })
    .with_trend("zero trend trace", move |rows: ArrayView2<'_, f64>| {
        trend_trace.borrow_mut().push(("trend", rows.nrows(), 0));
        Ok(Array2::zeros((rows.nrows(), 0)))
    })
    .unwrap()
    .with_covariance(
        "covariance trace",
        move |left: ArrayView2<'_, f64>,
              right: ArrayView2<'_, f64>,
              scales: ArrayView1<'_, f64>| {
            covariance_trace
                .borrow_mut()
                .push(("covariance", left.nrows(), right.nrows()));
            if callback_failure.get() {
                return Err(DesignOptError::Evaluation("kept prediction failure".into()));
            }
            Ok(Array2::from_shape_fn(
                (left.nrows(), right.nrows()),
                |(i, j)| {
                    let squared = left
                        .row(i)
                        .iter()
                        .zip(right.row(j))
                        .zip(scales.iter())
                        .map(|((&a, &b), &scale)| ((a - b) / scale).powi(2))
                        .sum::<f64>();
                    (-0.5 * squared).exp()
                },
            ))
        },
    )
    .unwrap();
    model
        .fit(
            array![[0.0, 0.0], [1.0, 1.0]].view(),
            array![[0.0], [1.0]].view(),
        )
        .unwrap();
    trace.borrow_mut().clear();
    let queries = array![[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]];
    model.predict(queries.view()).unwrap();
    assert_eq!(
        *trace.borrow(),
        vec![
            ("trend", 3, 0),
            ("covariance", 2, 1),
            ("covariance", 1, 1),
            ("covariance", 2, 1),
            ("covariance", 1, 1),
            ("covariance", 2, 1),
            ("covariance", 1, 1)
        ]
    );
    trace.borrow_mut().clear();
    model.predict(Array2::zeros((0, 2)).view()).unwrap();
    model.predict_selected(queries.view(), &[]).unwrap();
    assert!(trace.borrow().is_empty());
    fail.set(true);
    match model.predict(queries.view()) {
        Err(DesignOptError::Evaluation(message)) => assert_eq!(message, "kept prediction failure"),
        _ => panic!("The original callback evaluation error must propagate."),
    }
}

/// Keep duplicate designs exactly tied in uncertainty, boundary-margin, and expected-improvement scores.
/// Finite six-coordinate query rows repeat across full and partial prediction blocks.
#[test]
fn repeated_query_rows_keep_exact_acquisition_ties_across_prediction_blocks() {
    let samples = Array2::from_shape_fn((33, 6), |(row, column)| {
        ((row * 17 + column * 5) as f64 * 0.13).sin()
    });
    let measures = Array2::from_shape_fn((33, 2), |(row, column)| samples[[row, column]].sin());
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        standardize: false,
        noise_standard_deviation: Some((0.01_f64).sqrt().max(1e-3)),
        length_scales: vec![0.8],
        optimize_hyperparameters: false,
        ..Default::default()
    });
    model.fit(samples.view(), measures.view()).unwrap();
    let mut queries = Array2::from_shape_fn((130, 6), |(row, column)| {
        ((row * 11 + column * 3) as f64 * 0.19).cos()
    });
    let repeated = queries.row(0).to_owned();
    for row in [64, 129] {
        queries.row_mut(row).assign(&repeated);
    }
    let prediction = model.predict_latent(queries.view()).unwrap();
    let limits = ResponseLimits::new(
        Array1::from_vec(vec![-0.25; 2]),
        Array1::from_vec(vec![0.25; 2]),
    )
    .unwrap();
    let scores = [
        maximum_uncertainty(&prediction).unwrap(),
        gaussian_misclassification_acquisition(&prediction, &limits, 2.0).unwrap(),
        expected_improvement(&prediction, 0, -0.5, 0.01, OptimizationDirection::Minimize).unwrap(),
    ];
    for scores in scores {
        assert_eq!(scores[0].to_bits(), scores[64].to_bits());
        assert_eq!(scores[0].to_bits(), scores[129].to_bits());
    }
}

/// Preserve the analytic variance and first uncertainty winner for widely separated observations and zero/tiny responses.
/// Exactly symmetric queries form a tie. Small representable offsets also check nearby unequal uncertainty values.
#[test]
fn large_training_spread_preserves_variance_and_symmetric_or_nearby_uncertainty_winners() {
    let h = 257.0 / 2048.0;
    let noise = 0.1;
    let budget = (2048.0 * f64::EPSILON) * 2.0;
    for offset in [0.0, 1_099_511_627_776.0, -1_099_511_627_776.0] {
        let step = if offset == 0.0 {
            2.0_f64.powi(-44)
        } else {
            2.0_f64.powi(-10)
        };
        for near_shift in [-step, 0.0, step] {
            let samples = array![[offset], [offset + 65_536.0]];
            let queries = Array2::from_shape_fn((16, 1), |(row, _)| match row {
                0 => offset + 65_536.0 - h,
                1 => offset + h + near_shift,
                _ => offset + (row - 1) as f64 / 256.0,
            });
            for amplitude in [0.0, 1e-200] {
                let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
                    kernel_candidates: None,
                    basis_candidates: None,
                    signal_standard_deviation: Some(1.0),
                    noise_standard_deviation_lower_bound: Some(1e-3),
                    basis: GaussianBasis::Zero,
                    length_scales: vec![1.0],
                    standardize: false,
                    noise_standard_deviation: Some(f64::sqrt(noise)),
                    optimize_hyperparameters: false,
                    optimize_noise: false,
                    ..Default::default()
                });
                model
                    .fit(samples.view(), array![[amplitude], [-amplitude]].view())
                    .unwrap();
                for kind in [UncertaintyKind::Latent, UncertaintyKind::Response] {
                    let prediction = model
                        .predict_with_uncertainty(queries.view(), kind)
                        .unwrap();
                    let scores = maximum_uncertainty(&prediction).unwrap();
                    let deviations = prediction.standard_deviation.as_ref().unwrap();
                    let mut expected = Vec::new();
                    for row in 0..queries.nrows() {
                        let left = queries[[row, 0]] - samples[[0, 0]];
                        let right = queries[[row, 0]] - samples[[1, 0]];
                        let latent_variance =
                            1.0 - ((-left * left).exp() + (-right * right).exp()) / (1.0 + noise);
                        let variance = latent_variance
                            + if kind == UncertaintyKind::Response {
                                noise
                            } else {
                                0.0
                            };
                        expected.push(variance.sqrt());
                        assert!(
                            (deviations[[row, 0]].powi(2) - variance).abs() <= budget,
                            "offset={offset}, shift={near_shift}, amplitude={amplitude}, row={row}"
                        );
                    }
                    let actual_winner = (1..scores.len()).fold(0, |best, row| {
                        if scores[row] > scores[best] {
                            row
                        } else {
                            best
                        }
                    });
                    let expected_winner = (1..expected.len()).fold(0, |best, row| {
                        if expected[row] > expected[best] {
                            row
                        } else {
                            best
                        }
                    });
                    assert_eq!(actual_winner, expected_winner);
                    if near_shift == 0.0 {
                        assert_eq!(scores[0].to_bits(), scores[1].to_bits());
                    }
                }
            }
        }
    }
}

/// Protect approved mean accuracy and original first winners at large noise, including distinct near ties and tiny responses.
/// Single-query predictions supply the unchanged scalar reference without custom covariance or trend callbacks.
#[test]
fn large_noise_preserves_mean_accuracy_and_exact_or_near_uncertainty_winners() {
    let samples = array![[0.0], [65_536.0]];
    let h = 32_781.0 / 8_192.0;
    for amplitude in [0.5, 0.0, 1e-200] {
        for near_shift in [0.0, -1.0 / 33_554_432.0] {
            let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
                kernel_candidates: None,
                basis_candidates: None,
                signal_standard_deviation: Some(1.0),
                noise_standard_deviation_lower_bound: Some(1e-3),
                basis: GaussianBasis::Zero,
                length_scales: vec![1.0],
                noise_standard_deviation: Some((63.0_f64).sqrt().max(1e-3)),
                standardize: false,
                optimize_hyperparameters: false,
                optimize_noise: false,
                ..Default::default()
            });
            model
                .fit(samples.view(), array![[0.0], [amplitude]].view())
                .unwrap();
            let queries = Array2::from_shape_fn((16, 1), |(row, _)| match row {
                0 => 65_536.0 - h,
                1 => h + near_shift,
                _ => (row - 1) as f64 / 256.0,
            });
            for kind in [UncertaintyKind::Latent, UncertaintyKind::Response] {
                let batch = model
                    .predict_with_uncertainty(queries.view(), kind)
                    .unwrap();
                let scores = maximum_uncertainty(&batch).unwrap();
                let mut expected_scores = Vec::new();
                for row in 0..queries.nrows() {
                    let scalar = model
                        .predict_with_uncertainty(
                            queries.slice_axis(Axis(0), Slice::from(row..row + 1)),
                            kind,
                        )
                        .unwrap();
                    let scale = 1.0 + amplitude;
                    assert!(
                        (batch.mean[[row, 0]] / scale - scalar.mean[[0, 0]] / scale).abs()
                            <= (1024.0 * f64::EPSILON) * 2.0
                    );
                    let actual_deviation =
                        batch.standard_deviation.as_ref().unwrap()[[row, 0]] / scale;
                    let expected_deviation =
                        scalar.standard_deviation.as_ref().unwrap()[[0, 0]] / scale;
                    assert!(
                        (actual_deviation.powi(2) - expected_deviation.powi(2)).abs()
                            <= (2048.0 * f64::EPSILON) * 2.0
                    );
                    expected_scores.push(maximum_uncertainty(&scalar).unwrap()[0]);
                }
                let actual_winner = (1..scores.len()).fold(0, |best, row| {
                    if scores[row] > scores[best] {
                        row
                    } else {
                        best
                    }
                });
                let expected_winner = (1..expected_scores.len()).fold(0, |best, row| {
                    if expected_scores[row] > expected_scores[best] {
                        row
                    } else {
                        best
                    }
                });
                assert_eq!(expected_winner, 0);
                assert_eq!(actual_winner, expected_winner);
                if near_shift == 0.0 {
                    assert_eq!(scores[0].to_bits(), scores[1].to_bits());
                }
            }
        }
    }
}

/// Keep exact duplicate uncertainties and eligible-winner order when an extreme finite query extends a padded batch.
/// The appended row has the full-batch maximum. Selection among the original 65 eligible duplicates must retain row zero.
#[test]
fn unrelated_extreme_query_keeps_duplicate_batch_values_and_first_eligible_winner() {
    let h = 32_781.0 / 8_192.0;
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        signal_standard_deviation: Some(1.0),
        noise_standard_deviation_lower_bound: Some(1e-3),
        basis: GaussianBasis::Zero,
        length_scales: vec![1.0],
        noise_standard_deviation: Some((63.0_f64).sqrt().max(1e-3)),
        standardize: false,
        optimize_hyperparameters: false,
        optimize_noise: false,
        ..Default::default()
    });
    model
        .fit(
            array![[0.0], [65_536.0]].view(),
            array![[0.0], [0.0]].view(),
        )
        .unwrap();
    let queries = Array2::from_shape_fn(
        (66, 1),
        |(row, _)| if row < 65 { 65_536.0 - h } else { 1e101 },
    );
    let short = queries.slice_axis(Axis(0), Slice::from(..65));
    let before = model.predict_latent(short).unwrap();
    let after = model.predict_latent(queries.view()).unwrap();
    let scalar = model
        .predict_latent(queries.slice_axis(Axis(0), Slice::from(..1)))
        .unwrap();
    let before_scores = maximum_uncertainty(&before).unwrap();
    let after_scores = maximum_uncertainty(&after).unwrap();
    for row in 0..65 {
        assert_eq!(after_scores[row].to_bits(), after_scores[0].to_bits());
        assert_eq!(after_scores[row].to_bits(), before_scores[row].to_bits());
        assert_eq!(
            after_scores[row].to_bits(),
            scalar.standard_deviation.as_ref().unwrap()[[0, 0]].to_bits()
        );
    }
    let mut order: Vec<usize> = (0..66).collect();
    order.sort_by(|&left, &right| {
        after_scores[right]
            .total_cmp(&after_scores[left])
            .then(left.cmp(&right))
    });
    assert_eq!(&order[..2], &[65, 0]);
    let eligible_winner = (1..65).fold(0, |best, row| {
        if after_scores[row] > after_scores[best] {
            row
        } else {
            best
        }
    });
    assert_eq!(eligible_winner, 0);
}
