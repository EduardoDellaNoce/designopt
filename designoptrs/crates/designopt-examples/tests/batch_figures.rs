//! Behavior tests of the batch figure workflow: the drawn families, the encoded figure names,
//! and the case selection of a small box batch on the unit disk.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
use designopt_examples::batch_figures::{BatchFigureOptions, batch_box_metric_svgs};
use designopt_examples::unit_disk;
use designopt_sso::BoxSsoOptions;
use designopt_sso::batch::{
    BatchBoxRun, BatchCase, BatchConfiguration, BatchOptionValue, BatchPlotFamily, iter_batch_box,
    prepare_box_batch_cases,
};
use ndarray::array;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the declared cases `a` (`number_samples` 20, no reference) and `b` (`number_samples`
/// 30, reference `a`) and their runs: `prepare_box_batch_cases` over fixed options with
/// `maximum_iterations` 4 and a retained history, then `iter_batch_box` on the unit disk in
/// `[-1.2, 1.2]^2` from the initial box at the origin (the tutorial 02 problem) with a seeded
/// `ChaCha8Rng`.
fn small_batch() -> (Vec<BatchCase<BatchConfiguration>>, Vec<BatchBoxRun>) {
    let declared = |samples: f64| -> BatchConfiguration {
        [(
            "number_samples".to_string(),
            BatchOptionValue::Number(samples),
        )]
        .into_iter()
        .collect()
    };
    let cases = vec![
        BatchCase::new("a", None, declared(20.0)).unwrap(),
        BatchCase::new("b", Some("a".into()), declared(30.0)).unwrap(),
    ];
    let fixed = BoxSsoOptions {
        maximum_iterations: Some(4),
        retain_history: true,
        ..BoxSsoOptions::default()
    };
    let typed = prepare_box_batch_cases(&cases, &fixed).unwrap();
    let domain = DesignBox::new(array![-1.2, -1.2], array![1.2, 1.2]).unwrap();
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0]).unwrap();
    let runs: Vec<BatchBoxRun> = iter_batch_box(
        &typed,
        &mut unit_disk,
        &initial,
        &domain,
        &ChaCha8Rng::seed_from_u64(21),
        false,
        None,
    )
    .unwrap()
    .map(|run| run.expect("case runs").result)
    .collect();
    (cases, runs)
}

/// With the default families, the names hold the per-run views below `a/` and `b/`,
/// `PerformanceComparison-Evaluations`, `PerformanceComparisonFinal`, and
/// `OptionSensitivity/number_samples/a/Sensitivity`; they hold `PerformanceComparison-Cost` exactly
/// when the total evaluations of the two runs differ (read from the runs). Fixture:
/// [`small_batch`].
///
/// Regression: a workflow that loses a family or uses unencoded folder names.
#[test]
fn box_batch_figures_name_comparison_and_sensitivity_views() {
    let (cases, runs) = small_batch();
    let figures = batch_box_metric_svgs(&cases, &runs, &BatchFigureOptions::default()).unwrap();
    let names: Vec<&str> = figures.iter().map(|f| f.name.as_str()).collect();
    for name in [
        "a/TotalMeasure",
        "b/TotalMeasure",
        "PerformanceComparison-Evaluations",
        "PerformanceComparisonFinal",
        "OptionSensitivity/number_samples/a/Sensitivity",
    ] {
        assert!(names.contains(&name), "{name} in {names:?}");
    }
    let total = |run: &BatchBoxRun| {
        run.metrics
            .history
            .as_ref()
            .and_then(|history| history.last())
            .map(|last| last.cumulative_evaluations)
    };
    assert_eq!(
        names.contains(&"PerformanceComparison-Cost"),
        total(&runs[0]) != total(&runs[1])
    );
}

/// `plot_families = [comparison]` draws no per-run view and no `OptionSensitivity/` view, an empty
/// family list draws nothing, and an unknown case ID is an input error. Fixture: [`small_batch`].
///
/// Regression: ignored family or case selections.
#[test]
fn batch_figures_follow_the_selected_families_and_cases() {
    let (cases, runs) = small_batch();
    let comparison = BatchFigureOptions {
        plot_families: vec![BatchPlotFamily::Comparison],
        ..BatchFigureOptions::default()
    };
    let figures = batch_box_metric_svgs(&cases, &runs, &comparison).unwrap();
    assert!(!figures.is_empty());
    assert!(
        figures
            .iter()
            .all(|f| !f.name.contains('/') && f.name.starts_with("PerformanceComparison"))
    );
    let nothing = BatchFigureOptions {
        plot_families: Vec::new(),
        ..BatchFigureOptions::default()
    };
    assert!(
        batch_box_metric_svgs(&cases, &runs, &nothing)
            .unwrap()
            .is_empty()
    );
    let unknown = BatchFigureOptions {
        case_ids: Some(vec!["z".into()]),
        ..BatchFigureOptions::default()
    };
    assert!(matches!(
        batch_box_metric_svgs(&cases, &runs, &unknown),
        Err(DesignOptError::InvalidInput(message)) if message == "unknown case_ids: z"
    ));
}
