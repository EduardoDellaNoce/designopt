//! Protect common random starts, upfront validation, trace retention, and paired descriptive statistics.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryStatus, MeasureOptions, Region,
};
use designopt_sso::batch::*;
use designopt_sso::components::{
    ComponentLayout, ComponentSsoOptions, ComponentTerminationReason, ComponentTrimmingOptions,
};
use designopt_sso::{BoxSsoOptions, LeannessPolicy};
use ndarray::{Array2, ArrayView2, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Return one satisfied performance requirement and no physical requirements per input row.
fn acceptable_evaluator(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), -1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Confirm identical per-case generator starts without advancing the caller's generator.
#[test]
fn batch_stream_clones_one_random_start_and_validates_all_options_before_work() -> Result<()> {
    let baseline = ChaCha8Rng::seed_from_u64(8);
    let mut expected_rng = baseline.clone();
    let expected = expected_rng.random::<u64>();
    let cases = vec![
        BatchCase::new("reference", None, 1_usize)?,
        BatchCase::new("test", Some("reference".into()), 2)?,
    ];
    let mut stream = iter_batch(
        &cases,
        &baseline,
        |_| Ok(()),
        |_, rng| Ok(rng.random::<u64>()),
    )?;
    assert_eq!(
        stream
            .next()
            .expect("reference case")
            .expect("valid runner")
            .result,
        expected
    );
    assert_eq!(
        stream
            .next()
            .expect("test case")
            .expect("valid runner")
            .result,
        expected
    );
    assert!(stream.next().is_none());
    assert_eq!(baseline.clone().random::<u64>(), expected);
    let calls = Cell::new(0_usize);
    let invalid = vec![
        BatchCase::new("first", None, 1_usize)?,
        BatchCase::new("second", None, 0)?,
    ];
    assert!(
        iter_batch(
            &invalid,
            &baseline,
            |value| {
                if *value == 0 {
                    Err(DesignOptError::InvalidInput("zero option".into()))
                } else {
                    Ok(())
                }
            },
            |_, _| {
                calls.set(calls.get() + 1);
                Ok(())
            }
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    Ok(())
}

/// Keep a runner failure's typed source and stop before later case work.
#[test]
fn batch_failure_identifies_its_case_and_ends_the_stream() -> Result<()> {
    let cases = vec![
        BatchCase::new("failed", None, ())?,
        BatchCase::new("unrun", None, ())?,
    ];
    let baseline = ChaCha8Rng::seed_from_u64(1);
    let calls = Cell::new(0_usize);
    let mut stream = iter_batch(
        &cases,
        &baseline,
        |_| Ok(()),
        |_, _| {
            calls.set(calls.get() + 1);
            Err::<(), _>(DesignOptError::Numerical("fixture failure".into()))
        },
    )?;
    let failure = stream
        .next()
        .expect("first case is attempted")
        .expect_err("fixture must fail");
    assert_eq!(failure.case_id, "failed");
    assert!(matches!(failure.source, DesignOptError::Numerical(_)));
    assert!(stream.next().is_none());
    assert_eq!(calls.get(), 1);
    Ok(())
}

/// Compute unbiased sample variance and paired differences without converting missing observations to zero.
#[test]
fn descriptive_and_paired_statistics_preserve_missing_data_and_sample_size_limits() -> Result<()> {
    let summary = descriptive_statistics([Some(1.0), Some(2.0), None, Some(3.0)])?;
    assert_eq!(summary.count, 3);
    assert_eq!(summary.missing, 1);
    assert_eq!(summary.mean, Some(2.0));
    assert_eq!(summary.sample_variance, Some(1.0));
    assert!(
        (summary.standard_error.expect("three observations") - (1.0_f64 / 3.0).sqrt()).abs()
            < 1e-14
    );
    let paired = paired_difference_statistics([
        (Some(3.0), Some(1.0)),
        (Some(5.0), Some(2.0)),
        (None, Some(2.0)),
    ])?;
    assert_eq!(paired.mean, Some(2.5));
    assert_eq!(paired.sample_variance, Some(0.5));
    assert_eq!(paired.missing, 1);
    let singleton = descriptive_statistics([Some(4.0)])?;
    assert_eq!(singleton.mean, Some(4.0));
    assert_eq!(singleton.sample_variance, None);
    assert_eq!(descriptive_statistics([None])?.mean, None);
    assert!(descriptive_statistics([Some(f64::INFINITY)]).is_err());
    Ok(())
}

/// Keep variance invariant under a large offset and avoid overflowing an otherwise representable sample variance.
#[test]
fn sample_variance_preserves_small_spreads_and_representable_large_moments() -> Result<()> {
    for values in [[0.0, 2.0], [1e16, 1e16 + 2.0]] {
        let summary = descriptive_statistics(values.map(Some))?;
        assert!((summary.sample_variance.expect("two observations") - 2.0).abs() < 1e-14);
        assert!((summary.standard_error.expect("two observations") - 1.0).abs() < 1e-14);
        assert_eq!(summary.minimum, Some(values[0]));
        assert_eq!(summary.maximum, Some(values[1]));
    }
    // The central sum is 2e308 and overflows. Dividing it by n-1 gives representable variance 1e308.
    let large = descriptive_statistics([Some(0.0), Some(1e154), Some(-1e154)])?;
    assert!((large.sample_variance.expect("three observations") / 1e308 - 1.0).abs() < 1e-14);
    assert!(
        (large.standard_error.expect("three observations") / (1e154 / 3.0_f64.sqrt()) - 1.0).abs()
            < 1e-14
    );
    let tiny = descriptive_statistics([Some(0.0), Some(0.0), Some(4e-162)])?;
    assert!(tiny.sample_variance.expect("positive subnormal variance") > 0.0);
    assert!(tiny.standard_error.expect("representable standard error") > 0.0);
    let constant = descriptive_statistics([Some(1e308), Some(1e308)])?;
    assert_eq!(constant.sample_variance, Some(0.0));
    assert_eq!(constant.standard_error, Some(0.0));
    assert!(matches!(
        descriptive_statistics([Some(1e308), Some(-1e308)]),
        Err(DesignOptError::Numerical(_))
    ));
    assert!(matches!(
        descriptive_statistics([Some(0.0), Some(1e-200)]),
        Err(DesignOptError::Numerical(_))
    ));
    Ok(())
}

/// Metrics-only streaming preserves final geometry and actual work while releasing the complete result.
#[test]
fn box_batch_retention_changes_evidence_storage_without_changing_search_work()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let options = BoxSsoOptions {
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(1),
        number_samples: 4,
        retain_history: false,
        apply_leanness: LeannessPolicy::Never,
        ..BoxSsoOptions::default()
    };
    let cases = vec![BatchCase::new("same", None, options)?];
    let baseline = ChaCha8Rng::seed_from_u64(4);
    let kept = iter_batch_box(
        &cases,
        &mut acceptable_evaluator,
        &domain,
        &domain,
        &baseline,
        true,
        None,
    )?
    .next()
    .expect("one case")?;
    let light = iter_batch_box(
        &cases,
        &mut acceptable_evaluator,
        &domain,
        &domain,
        &baseline,
        false,
        None,
    )?
    .next()
    .expect("one case")?;
    assert_eq!(kept.result.solution_space, light.result.solution_space);
    assert_eq!(kept.result.metrics.evaluated_rows, 4);
    assert_eq!(light.result.metrics.evaluated_rows, 4);
    assert!(light.result.metrics.history.is_none());
    assert!(kept.result.optimization_result.is_some());
    assert!(light.result.optimization_result.is_none());
    assert_eq!(light.result.executed_options.number_samples, 4);
    assert_eq!(light.result.metrics.normalized_box_volume, Some(1.0));
    Ok(())
}

/// Box metrics hold the per-iteration series of DesignOptPy, normalized by the configured domain measure.
/// Regression: only the final volume was normalized, and the series of interval sizes, change ratios, and label counts did not exist.
#[test]
fn box_metrics_hold_series_normalized_by_the_configured_domain_measure() -> Result<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 4.0])?;
    let initial = DesignBox::new(array![0.5, 1.0], array![1.5, 3.0])?;
    let options = BoxSsoOptions {
        number_samples: 4,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(0),
        adaptive_growth: false,
        growth_rate: 0.0,
        ..BoxSsoOptions::default()
    };
    let result = designopt_sso::optimize_box(
        &mut acceptable_evaluator,
        &initial,
        &domain,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    let metrics = postprocess_box(&result)?;
    assert_eq!(metrics.domain_measure, Some(8.0));
    assert_eq!(metrics.exploration_span, Some((0, 1)));
    assert_eq!(metrics.consolidation_span, None);
    assert!(!metrics.is_using_requirement_spaces);
    let history = metrics.history.expect("history is retained by default");
    assert_eq!(history[0].good_count, 4);
    assert_eq!(history[0].normalized_measure_after_trim, Some(2.0 / 8.0));
    // The first iteration has the predecessor zero, so its ratio is undefined.
    assert!(history[0].ratio_measure_change_after_trim.is_nan());
    assert_eq!(history[1].ratio_measure_change_after_trim, 1.0);
    assert_eq!(history[0].interval_size_after_trim, vec![1.0, 2.0]);
    assert_eq!(
        history[0].normalized_interval_size_after_trim,
        vec![0.5, 0.5]
    );
    assert_eq!(
        history[1].ratio_interval_size_change_after_trim,
        vec![1.0, 1.0]
    );
    assert_eq!(history[1].cumulative_evaluations, 8);
    Ok(())
}

/// A non-finite domain measure keeps the completed run, and the matching metrics are unavailable.
/// Regression: this summary failure returned an error and ended the batch stream.
#[test]
fn unavailable_summary_measure_keeps_the_completed_run() -> Result<()> {
    let domain = DesignBox::new(array![-1e308, -1e308], array![1e308, 1e308])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let options = BoxSsoOptions {
        number_samples: 4,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        adaptive_growth: false,
        growth_rate: 0.0,
        ..BoxSsoOptions::default()
    };
    let result = designopt_sso::optimize_box(
        &mut acceptable_evaluator,
        &initial,
        &domain,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    let metrics = postprocess_box(&result)?;
    assert_eq!(metrics.domain_measure, None);
    assert_eq!(metrics.normalized_box_volume, None);
    assert_eq!(metrics.final_box_volume, Some(1.0));
    let history = metrics.history.expect("history is retained by default");
    assert_eq!(history[0].normalized_measure_after_trim, None);
    Ok(())
}

/// Component metrics hold total, normalized, ratio, and padding series, and keep the per-component uncertainty.
/// Regression: component metrics held only the per-component measures of each iteration.
#[test]
fn component_metrics_hold_total_normalized_ratio_and_padding_series() -> Result<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 4.0])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = vec![
        Region::BoundingBox(
            BoundingBoxRegion::from_box(
                DesignBox::new(array![0.0], array![2.0])?,
                DesignBox::new(array![0.0], array![2.0])?,
            )
            .unwrap(),
        ),
        Region::BoundingBox(
            BoundingBoxRegion::from_box(
                DesignBox::new(array![0.0], array![4.0])?,
                DesignBox::new(array![0.0], array![4.0])?,
            )
            .unwrap(),
        ),
    ];
    let options = ComponentSsoOptions {
        number_samples: 4,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(0),
        adaptive_growth: false,
        growth_rate: 0.0,
        use_padding: false,
        ..ComponentSsoOptions::default()
    };
    let result = designopt_sso::components::optimize_components_seeded(
        &mut acceptable_evaluator,
        &regions,
        &domain,
        &layout,
        &options,
        4,
    )?;
    let metrics = postprocess_components(&result)?;
    let history = metrics.history.expect("iterations are retained by default");
    assert_eq!(metrics.exploration_span, Some((0, 1)));
    // The product runs in logarithms, so totals hold rounding.
    let close = |value: Option<f64>, expected: f64| {
        assert!((value.expect("available value") - expected).abs() < 1e-12);
    };
    close(history[0].measure_before_trim, 8.0);
    close(history[0].normalized_measure_before_trim, 1.0);
    close(history[0].normalized_component_measure_before_trim[1], 1.0);
    // The first iteration has the predecessor zero, so its ratio is undefined.
    assert_eq!(history[0].ratio_measure_change_before_trim, None);
    close(history[1].ratio_measure_change_before_trim, 1.0);
    close(
        history[1].ratio_component_measure_change_before_trim[0],
        1.0,
    );
    assert_eq!(history[0].padding_ratio, 0.0);
    assert_eq!(history[0].good_count, 4);
    assert_eq!(history[1].cumulative_evaluations, 8);
    assert!(history[0].measures_before[0].exact);
    Ok(())
}

/// One scale factor covers every case and resolved phase. Row and iteration caps stay independent.
#[test]
fn common_case_limits_scale_all_schedules_before_independent_phase_caps() -> Result<()> {
    let cases = vec![
        BatchCase::new(
            "large",
            None,
            BoxSsoOptions {
                number_samples: 80,
                exploration_samples: vec![40, 80],
                consolidation_samples: vec![20],
                maximum_exploration_iterations: Some(4),
                maximum_consolidation_iterations: Some(3),
                ..Default::default()
            },
        )?,
        BatchCase::new(
            "small",
            None,
            BoxSsoOptions {
                number_samples: 20,
                maximum_exploration_iterations: Some(4),
                maximum_consolidation_iterations: Some(3),
                ..Default::default()
            },
        )?,
    ];
    let prepared = prepare_box_case_limits(
        &cases,
        Some(&BatchCaseLimits {
            sample_count: Some(20),
            maximum_iterations: Some(2),
            maximum_function_evaluations: Some(1),
        }),
    )?;
    assert_eq!(
        prepared.executed_options[0].exploration_samples,
        vec![10, 20]
    );
    assert_eq!(prepared.executed_options[0].consolidation_samples, vec![5]);
    assert_eq!(prepared.executed_options[1].exploration_samples, vec![5]);
    for options in &prepared.executed_options {
        assert_eq!(options.phase_iterations()?, (2, 2));
        assert_eq!(options.maximum_function_evaluations, Some(1));
    }
    assert_eq!(prepared.diagnostics.changed_cases, vec!["large", "small"]);
    assert_eq!(cases[0].options.number_samples, 80);
    Ok(())
}

/// Preserve component measurement exactness, unavailable history, and real work in metrics-only streaming.
#[test]
fn component_batch_preserves_measurement_diagnostics_when_full_results_are_released()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let initial = vec![Region::BoundingBox(BoundingBoxRegion::from_box(
        domain.clone(),
        domain.clone(),
    )?)];
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(1),
        number_samples: 4,
        retain_iterations: false,
        ..ComponentSsoOptions::default()
    };
    let cases = vec![BatchCase::new("component", None, options)?];
    let baseline = ChaCha8Rng::seed_from_u64(9);
    let result = iter_batch_components(
        &cases,
        &mut acceptable_evaluator,
        &initial,
        &domain,
        &layout,
        &baseline,
        false,
        None,
    )?
    .next()
    .expect("one case")?;
    assert_eq!(result.result.metrics.evaluated_rows, 4);
    assert_eq!(result.result.metrics.final_measure, Some(1.0));
    assert!(result.result.metrics.final_component_measures[0].exact);
    assert_eq!(
        result.result.metrics.final_component_measures[0].standard_error,
        Some(0.0)
    );
    assert!(result.result.metrics.history.is_none());
    assert!(result.result.optimization_result.is_none());
    assert_eq!(result.result.solution_space.len(), 1);
    Ok(())
}

/// Preserve unavailable initial measures and unchanged regions without executing the model in either retention mode.
#[test]
fn component_batch_initial_measure_limit_retains_unavailable_measure_and_zero_model_work()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let initial = vec![Region::BoundingBox(BoundingBoxRegion::new(domain.clone())?)];
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        number_samples: 4,
        retain_iterations: false,
        trimming: ComponentTrimmingOptions {
            measure: MeasureOptions {
                number_samples: Some(4),
                maximum_membership_rows: Some(0),
                prefer_exact: false,
                ..MeasureOptions::default()
            },
            ..ComponentTrimmingOptions::default()
        },
        ..ComponentSsoOptions::default()
    };
    let cases = vec![BatchCase::new("initial-measure-limit", None, options)?];
    let baseline = ChaCha8Rng::seed_from_u64(11);
    let calls = Cell::new(0_usize);
    let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        calls.set(calls.get() + 1);
        acceptable_evaluator(samples)
    };
    for retain_result in [true, false] {
        let run = iter_batch_components(
            &cases,
            &mut evaluator,
            &initial,
            &domain,
            &layout,
            &baseline,
            retain_result,
            None,
        )?
        .next()
        .expect("one case")?;
        let metrics = &run.result.metrics;
        assert_eq!(
            metrics.termination_reason,
            ComponentTerminationReason::NotRun
        );
        assert!(
            metrics
                .termination_reasons
                .contains(&ComponentTerminationReason::WorkLimit)
        );
        assert_eq!(metrics.geometry_status, Some(GeometryStatus::WorkLimit));
        assert_eq!(metrics.final_measure, None);
        assert!(metrics.final_component_measures.is_empty());
        assert_eq!(metrics.iterations, 0);
        assert_eq!(metrics.evaluated_rows, 0);
        assert_eq!(metrics.evaluation_batches, 0);
        assert_eq!(metrics.sampler_proposals, 0);
        assert_eq!(calls.get(), 0);
        assert_eq!(run.result.solution_space.len(), initial.len());
        assert_eq!(run.result.solution_space[0].bounds(), initial[0].bounds());
        assert_eq!(
            run.result.solution_space[0].sampling_box(),
            initial[0].sampling_box()
        );
        assert_eq!(run.result.optimization_result.is_some(), retain_result);
        if let Some(full) = &run.result.optimization_result {
            assert_eq!(full.final_measure, None);
            assert!(full.final_component_measures.is_empty());
        }
    }
    Ok(())
}

/// Protects the equalized-cases signal: limits that make two cases equal reach the caller.
#[test]
fn batch_stream_reports_cases_that_limits_make_equal()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let options = |number_samples| BoxSsoOptions {
        number_samples,
        ..BoxSsoOptions::default()
    };
    let cases = vec![
        BatchCase::new("first", None, options(10))?,
        BatchCase::new("second", None, options(20))?,
    ];
    let mut evaluator = acceptable_evaluator;
    let stream = iter_batch_box(
        &cases,
        &mut evaluator,
        &domain,
        &domain,
        &ChaCha8Rng::seed_from_u64(1),
        false,
        Some(&BatchCaseLimits {
            maximum_iterations: Some(0),
            ..BatchCaseLimits::default()
        }),
    )?;
    assert_eq!(
        stream.limit_diagnostics.changed_cases,
        vec!["first".to_string(), "second".to_string()]
    );
    Ok(())
}
