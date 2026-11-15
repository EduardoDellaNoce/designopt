//! Protect component trimming and leanness results when hull trials run on several workers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_core::parallel::WorkerCount;
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentTrimData, ComponentTrimmingOptions,
    initialize_component_regions, make_components_lean, trim_components,
};
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return a result as JSON without its elapsed times, which are the only values that may differ.
fn without_times(value: impl serde::Serialize) -> serde_json::Value {
    let mut value = serde_json::to_value(value).expect("results serialize");
    let record = value.as_object_mut().expect("results are records");
    record.remove("timings");
    record.remove("elapsed_seconds");
    value
}

/// Component trimming and leanness of two hull components give the same results with one and three workers.
/// Protects against parallel hull trials that change a selected cut, a count, a status, or a record.
#[test]
fn hull_trials_give_the_serial_results_for_three_workers() {
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2, 3]], 4).unwrap();
    let domain = DesignBox::new(Array1::zeros(4), Array1::ones(4)).unwrap();
    let regions = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[
            ComponentRegionKind::ConvexHull,
            ComponentRegionKind::ConvexHull,
        ],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let rows = 60;
    let samples = Array2::from_shape_fn((rows, 4), |(i, j)| {
        ((i * (7 + 2 * j) + 3 * j) % 61) as f64 / 61.0
    });
    // A row is acceptable when both local points lie near the center of their component.
    let score = Array1::from_shape_fn(rows, |i| {
        let local = |first: usize| {
            (samples[[i, first]] - 0.5).powi(2) + (samples[[i, first + 1]] - 0.5).powi(2) - 0.12
        };
        local(0).max(local(2))
    });
    let acceptable = score.mapv(|value| value <= 0.0);
    let useful = Array1::from_elem(rows, true);
    let serial_options = ComponentTrimmingOptions {
        retain_diagnostics: true,
        ..Default::default()
    };
    let parallel_options = ComponentTrimmingOptions {
        workers: WorkerCount::new(3).expect("three is positive"),
        ..serial_options.clone()
    };
    let trim = |options: &ComponentTrimmingOptions| {
        trim_components(
            &regions,
            &layout,
            samples.view(),
            acceptable.view(),
            useful.view(),
            score.view(),
            options,
            &mut ChaCha8Rng::seed_from_u64(3),
        )
        .unwrap()
    };
    let serial = trim(&serial_options);
    let parallel = trim(&parallel_options);
    assert!(
        serial.candidates_evaluated > 0,
        "the fixture runs hull trials"
    );
    assert_eq!(without_times(&serial), without_times(&parallel));
    // Leanness removes the rows that are not useful from the trimmed hulls. Each fourth row is not useful,
    // so acceptable rows inside the hulls become leanness targets.
    let data = ComponentTrimData {
        samples: samples.clone(),
        acceptable: acceptable.clone(),
        useful: Array1::from_shape_fn(rows, |i| acceptable[i] && i % 4 != 0),
        score: score.clone(),
        is_auxiliary: Array1::from_elem(rows, false),
    };
    let lean = |options: &ComponentTrimmingOptions| {
        make_components_lean(&serial.candidate_regions, &layout, &data, options).unwrap()
    };
    let serial_lean = lean(&serial_options);
    let parallel_lean = lean(&parallel_options);
    assert_eq!(without_times(&serial_lean), without_times(&parallel_lean));
}
