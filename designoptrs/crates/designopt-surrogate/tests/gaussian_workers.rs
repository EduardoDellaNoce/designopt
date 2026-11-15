//! Behavior checks for the opt-in worker count of Gaussian-process fitting and prediction.
//!
//! The worker count changes only the schedule. Each test runs one fixture with one and with three workers
//! and compares every reported value, status, score, counter, history, and prediction bit.

use designopt_core::parallel::WorkerCount;
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2};
use std::cell::RefCell;
use std::rc::Rc;

/// Return smooth two-input observations with two outputs, one row per point, from a fixed point set.
fn observations(points: usize) -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((points, 2), |(i, j)| {
        ((i * (3 + 2 * j) + j) % points) as f64 / points as f64
    });
    let y = Array2::from_shape_fn((points, 2), |(i, output)| {
        let (a, b) = (x[[i, 0]], x[[i, 1]]);
        if output == 0 {
            (4.0 * a).sin() + b * b
        } else {
            a * b + 0.1 * (7.0 * b).cos()
        }
    });
    (x, y)
}

/// Return query rows that cover the unit square, in a fixed order.
fn queries(rows: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, 2), |(i, j)| {
        ((i * (7 + 4 * j) + 3 * j) % rows) as f64 / rows as f64 * 1.2 - 0.1
    })
}

/// Return the complete fit evidence without elapsed times, which are the only outputs that may change.
/// The debug text of a float round-trips its value, so equal texts mean equal values.
fn fit_evidence(model: &GaussianProcessSurrogate) -> String {
    let mut diagnostics = model.diagnostics.clone().expect("fitted model");
    diagnostics.elapsed_seconds = 0.0;
    for output in &mut diagnostics.outputs {
        output.elapsed_seconds = 0.0;
    }
    format!(
        "{diagnostics:?} {:?} {:?} {:?} {:?}",
        model.fitted_length_scales(),
        model.fitted_signal_standard_deviation(),
        model.fitted_noise_standard_deviation(),
        model.fitted_log_marginal_likelihood()
    )
}

/// Return the bits of an array, for exact comparisons that also separate signed zeros.
fn bits(values: &Array2<f64>) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The default family search (five kernels, four trends, five folds) selects the same family,
/// with the same scores, fit counts, likelihood evaluations, histories, and fitted values, with three workers.
/// A selection loss runs on the calling thread and receives the same held-out means in the same order.
/// Protects against a parallel family search that changes the selection, a counter, or the callback order.
#[test]
fn family_search_keeps_every_output_with_three_workers() {
    let (x, y) = observations(14);
    let y = y.select(ndarray::Axis(1), &[0]);
    let run = |workers: usize| {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let record = Rc::clone(&calls);
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            retain_history: true,
            workers: WorkerCount::new(workers).unwrap(),
            ..Default::default()
        })
        .with_selection_loss(
            "recorded_squared_error",
            move |truth: ArrayView2<'_, f64>, prediction: ArrayView2<'_, f64>| {
                record
                    .borrow_mut()
                    .push(prediction.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                Ok((&truth - &prediction).mapv(|v| v * v).sum())
            },
        )
        .unwrap();
        model.fit(x.view(), y.view()).unwrap();
        let prediction = model.predict(queries(9).view()).unwrap();
        let evidence = fit_evidence(&model);
        (evidence, bits(&prediction.mean), calls.take())
    };
    let serial = run(1);
    let parallel = run(3);
    assert!(serial.0.contains("model_selection_fit_count: 100"));
    assert_eq!(serial.0, parallel.0);
    assert_eq!(serial.1, parallel.1);
    // One check of the configured loss and twenty candidate scores.
    assert_eq!(serial.2.len(), 21);
    assert_eq!(serial.2, parallel.2);
}

/// Four optimizer starts of one fixed family give the same trials, accepted start, request counters,
/// likelihood evaluations, history, and hyperparameters with three workers.
/// Protects against a parallel start search that changes the seeded start points or the merge in start order.
#[test]
fn optimizer_starts_keep_the_search_evidence_with_three_workers() {
    let (x, y) = observations(16);
    let run = |workers: usize| {
        let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
            kernel_candidates: None,
            basis_candidates: None,
            kernel: GaussianKernel::Matern52,
            optimizer_starts: 4,
            seed: 11,
            retain_history: true,
            workers: WorkerCount::new(workers).unwrap(),
            ..Default::default()
        });
        model.fit(x.view(), y.view()).unwrap();
        fit_evidence(&model)
    };
    let serial = run(1);
    assert!(serial.contains("start_index: 3"));
    assert_eq!(serial, run(3));
}

/// A query batch that is large enough to be split into row chunks keeps every mean and deviation bit with
/// three workers, for the response, latent, mean-only, and selected-output predictions.
/// The worker count is changed after the fit, because prediction reads the current options.
/// Protects against row chunks that reorder, drop, or recompute rows differently.
#[test]
fn large_prediction_batches_keep_their_values_with_three_workers() {
    let (x, y) = observations(40);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        optimize_hyperparameters: false,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let rows = queries(9_000);
    let predict = |model: &GaussianProcessSurrogate| {
        let response = model.predict(rows.view()).unwrap();
        let latent = model.predict_latent(rows.view()).unwrap();
        let selected = model.predict_selected(rows.view(), &[1, 1]).unwrap();
        [
            bits(&response.mean),
            bits(response.standard_deviation.as_ref().unwrap()),
            bits(latent.standard_deviation.as_ref().unwrap()),
            bits(&model.predict_mean(rows.view()).unwrap()),
            bits(selected.standard_deviation.as_ref().unwrap()),
        ]
    };
    let serial = predict(&model);
    model.options.workers = WorkerCount::new(3).unwrap();
    assert_eq!(serial, predict(&model));
}

/// The largest accepted worker count, set after the fit, predicts a batch that is large enough to be split
/// with the bits of one worker.
/// Protects against row-chunk sizing that multiplied the worker count by four before it bounded the count by
/// the rows: the product overflowed, which panicked in a debug build and divided by zero in a release build.
#[test]
fn an_oversized_worker_count_predicts_with_the_one_worker_bits() {
    let (x, y) = observations(40);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        optimize_hyperparameters: false,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let rows = queries(9_000);
    let predict = |model: &GaussianProcessSurrogate| {
        let response = model.predict(rows.view()).unwrap();
        [
            bits(&response.mean),
            bits(response.standard_deviation.as_ref().unwrap()),
        ]
    };
    let serial = predict(&model);
    model.options.workers = WorkerCount::new(usize::MAX).unwrap();
    assert_eq!(serial, predict(&model));
}
