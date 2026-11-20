//! Protect box stage timing availability, skipped stages, and elapsed-time accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{
    BoxIterationRecord, BoxSsoCallbacks, BoxSsoOptions, IterationTimings, LeannessPolicy,
    optimize_box_with,
};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Check finite nonnegative seconds against the containing iteration and run, with clock slack.
/// The inputs are one completed iteration's stage summary and its containing run's elapsed seconds.
/// This checks accounting bounds without requiring any stage to take a minimum time.
/// Every stage of the shared `IterationTimings` takes part, also `grow`, `count`, and `convergence`.
fn assert_stage_accounting(timings: &IterationTimings, run_seconds: f64) {
    let stages = [
        timings.adapt_growth_rate,
        timings.grow,
        timings.generate,
        timings.evaluate,
        timings.label,
        timings.count,
        timings.shape,
        timings.prepare,
        timings.trimming_order,
        timings.trim,
        timings.leanness,
        timings.measure,
        timings.convergence,
    ];
    for seconds in stages {
        assert!(seconds.is_finite() && seconds >= 0.0);
    }
    assert!(timings.total.is_finite() && timings.total >= 0.0);
    assert!(run_seconds.is_finite() && run_seconds >= 0.0);
    let slack = 0.01;
    assert!(stages.iter().sum::<f64>() <= timings.total + slack);
    assert!(timings.total <= run_seconds + slack);
}

/// A trimmed batch exposes stage summaries to progress with either history-retention setting.
/// Fixed finite samples produce the same retained box while leanness is enabled or disabled.
#[test]
fn stage_summaries_remain_available_without_history() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    for (retain_history, leanness) in [
        (true, LeannessPolicy::Always),
        (false, LeannessPolicy::Always),
        (false, LeannessPolicy::Never),
    ] {
        let mut sampler = |_box: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
            Ok(array![[-0.8], [0.0], [0.8]])
        };
        let mut evaluator = |_samples: ArrayView2<'_, f64>| {
            DesignEvaluation::new(array![[1.0], [-1.0], [1.0]], array![[-1.0], [-1.0], [-1.0]])
        };
        let mut observed = Vec::new();
        let mut progress = |record: &BoxIterationRecord| {
            assert!(record.trimming.is_some());
            observed.push(record.timings.clone());
            false
        };
        let result = optimize_box_with(
            &mut evaluator,
            &bounds,
            &bounds,
            &BoxSsoOptions {
                number_samples: 3,
                maximum_exploration_iterations: Some(0),
                maximum_consolidation_iterations: Some(1),
                retain_history,
                apply_leanness: leanness,
                ..BoxSsoOptions::default()
            },
            &mut ChaCha8Rng::seed_from_u64(7),
            &mut BoxSsoCallbacks {
                sampler: Some(&mut sampler),
                progress: Some(&mut progress),
                ..BoxSsoCallbacks::default()
            },
        )?;
        assert_eq!(result.n_iterations, 1);
        assert_eq!(observed.len(), 1);
        assert_eq!(result.iterations.len(), usize::from(retain_history));
        assert_eq!(result.candidate_box.lower(), &array![-0.4]);
        assert_eq!(result.candidate_box.upper(), &array![0.4]);
        assert_stage_accounting(&observed[0], result.elapsed_seconds);
        if leanness == LeannessPolicy::Never {
            assert_eq!(observed[0].leanness, 0.0);
        }
    }
    Ok(())
}

/// Pure consolidation skips ordinary trimming while retaining its separate leanness and measurement summaries.
/// Three finite rows keep only the middle row useful and produce a lean interval of width 0.8.
#[test]
fn pure_consolidation_keeps_leanness_separate_from_skipped_trimming() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut sampler = |_box: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [-1.0], [-1.0]], array![[1.0], [-1.0], [1.0]])
    };
    let result = optimize_box_with(
        &mut evaluator,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 3,
            maximum_exploration_iterations: Some(0),
            maximum_consolidation_iterations: Some(1),
            apply_leanness: LeannessPolicy::Always,
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ..BoxSsoCallbacks::default()
        },
    )?;
    let record = &result.iterations[0];
    assert!(!record.rolled_back);
    assert!(record.trimming.is_none());
    assert_eq!(record.timings.trimming_order, 0.0);
    assert_eq!(record.timings.trim, 0.0);
    assert_eq!(record.measure_after, 0.8);
    assert_eq!(result.candidate_box.lower(), &array![-0.4]);
    assert_eq!(result.candidate_box.upper(), &array![0.4]);
    assert_stage_accounting(&record.timings, result.elapsed_seconds);
    Ok(())
}

/// A batch with no acceptable row keeps its prior interval and reports skipped trimming stages as zero.
/// The finite three-row batch still exposes a finite nonnegative candidate-measurement duration.
#[test]
fn rollback_reports_zero_for_skipped_trimming_stages() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut sampler = |_box: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[1.0], [1.0], [1.0]], array![[-1.0], [-1.0], [-1.0]])
    };
    let result = optimize_box_with(
        &mut evaluator,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 3,
            maximum_exploration_iterations: Some(0),
            maximum_consolidation_iterations: Some(1),
            apply_leanness: LeannessPolicy::Always,
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ..BoxSsoCallbacks::default()
        },
    )?;
    let record = &result.iterations[0];
    assert!(record.rolled_back);
    assert!(record.trimming.is_none());
    assert_eq!(record.timings.trimming_order, 0.0);
    assert_eq!(record.timings.trim, 0.0);
    assert_eq!(record.timings.leanness, 0.0);
    assert_eq!(result.candidate_box, bounds);
    assert_stage_accounting(&record.timings, result.elapsed_seconds);
    Ok(())
}
