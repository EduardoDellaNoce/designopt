//! Protect the collecting batch runners: one or three workers give the records of the serial stream.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::{BoundingBoxRegion, Region};
use designopt_sso::BoxSsoOptions;
use designopt_sso::batch::*;
use designopt_sso::components::{ComponentLayout, ComponentSsoOptions};
use ndarray::{Array2, ArrayView2, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

/// Return one performance deficit per row: the squared distance from (0.4, 0.6) minus 0.09.
/// Rows inside the disk of radius 0.3 are good. There are no physical feasibility requirements.
fn disk_evaluator(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        let x = samples[[row, 0]] - 0.4;
        let y = samples[[row, 1]] - 0.6;
        x * x + y * y - 0.09
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Serialize a record and remove every wall-time field, which depends on processor load.
/// Input: any serializable record. Output: its JSON value without `elapsed_seconds`, `timings`,
/// `cumulative_seconds`, and `finalization_timings` entries, at any depth.
fn without_times(record: &impl Serialize) -> serde_json::Value {
    fn strip(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(entries) => {
                for key in [
                    "elapsed_seconds",
                    "timings",
                    "cumulative_seconds",
                    "finalization_timings",
                ] {
                    entries.remove(key);
                }
                entries.values_mut().for_each(strip);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(record).expect("batch records serialize");
    strip(&mut value);
    value
}

/// Return the worker counts under test: the serial loop and three threads.
fn worker_counts() -> [WorkerCount; 2] {
    [
        WorkerCount::ONE,
        WorkerCount::new(3).expect("positive count"),
    ]
}

/// Regression: a parallel generic runner that returned the first failure in time, or that gave cases
/// other generator starts, would depend on the thread schedule and differ from `run_batch`.
#[test]
fn parallel_generic_batch_returns_the_serial_records_and_first_failure()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let baseline = ChaCha8Rng::seed_from_u64(21);
    let cases = (0..6)
        .map(|index| BatchCase::new(format!("case-{index}"), None, index))
        .collect::<Result<Vec<_>>>()?;
    let draw = |case: &BatchCase<u64>, rng: &mut ChaCha8Rng| -> Result<u64> {
        Ok(rng.random::<u64>().wrapping_add(case.options))
    };
    let serial = run_batch(&cases, &baseline, |_| Ok(()), draw)?;
    let failing = |case: &BatchCase<u64>, rng: &mut ChaCha8Rng| -> Result<u64> {
        if case.options == 2 || case.options == 4 {
            return Err(DesignOptError::Evaluation(format!("case {}", case.options)));
        }
        draw(case, rng)
    };
    let serial_failure = run_batch(&cases, &baseline, |_| Ok(()), failing).unwrap_err();
    for workers in worker_counts() {
        let parallel = run_batch_parallel(&cases, &baseline, |_| Ok(()), workers, draw)?;
        assert_eq!(without_times(&parallel), without_times(&serial));
        let failure =
            run_batch_parallel(&cases, &baseline, |_| Ok(()), workers, failing).unwrap_err();
        assert_eq!(failure.case_id, serial_failure.case_id);
        assert_eq!(failure.to_string(), serial_failure.to_string());
    }
    Ok(())
}

/// Regression: a parallel box batch that shared one generator or one evaluator between threads would
/// give other boxes, metrics, traces, or counters than the serial stream.
#[test]
fn parallel_box_batch_equals_the_serial_stream_for_one_and_three_workers()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![0.35, 0.55], array![0.45, 0.65])?;
    let cases = [(12, 0.05), (16, 0.1), (20, 0.15), (12, 0.2)]
        .into_iter()
        .enumerate()
        .map(|(index, (number_samples, growth_rate))| {
            BatchCase::new(
                format!("box-{index}"),
                None,
                BoxSsoOptions {
                    number_samples,
                    growth_rate,
                    maximum_iterations: Some(6),
                    ..BoxSsoOptions::default()
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let baseline = ChaCha8Rng::seed_from_u64(5);
    let limits = BatchCaseLimits {
        maximum_function_evaluations: Some(60),
        ..BatchCaseLimits::default()
    };
    let mut evaluator = disk_evaluator;
    let stream = iter_batch_box(
        &cases,
        &mut evaluator,
        &initial,
        &domain,
        &baseline,
        true,
        Some(&limits),
    )?;
    let stream_diagnostics = without_times(&stream.limit_diagnostics);
    let serial = stream.collect::<std::result::Result<Vec<_>, _>>()?;
    for workers in worker_counts() {
        let collected = run_batch_box_parallel(
            &cases,
            || disk_evaluator,
            &initial,
            &domain,
            &baseline,
            true,
            Some(&limits),
            workers,
        )?;
        assert_eq!(
            without_times(&collected.limit_diagnostics),
            stream_diagnostics
        );
        assert_eq!(without_times(&collected.runs?), without_times(&serial));
    }
    Ok(())
}

/// Regression: a parallel component batch that shared regions, a generator, or an evaluator between
/// threads would give other regions, metrics, or counters than the metrics-only serial stream.
#[test]
fn parallel_component_batch_equals_the_metrics_only_stream_for_one_and_three_workers()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let initial = vec![
        Region::BoundingBox(BoundingBoxRegion::from_box(
            DesignBox::new(array![0.0], array![1.0])?,
            DesignBox::new(array![0.35], array![0.45])?,
        )?),
        Region::BoundingBox(BoundingBoxRegion::from_box(
            DesignBox::new(array![0.0], array![1.0])?,
            DesignBox::new(array![0.55], array![0.65])?,
        )?),
    ];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let cases = [10, 14, 18]
        .into_iter()
        .enumerate()
        .map(|(index, number_samples)| {
            BatchCase::new(
                format!("component-{index}"),
                None,
                ComponentSsoOptions {
                    number_samples,
                    maximum_iterations: Some(4),
                    ..ComponentSsoOptions::default()
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let baseline = ChaCha8Rng::seed_from_u64(13);
    let serial = iter_batch_components(
        &cases,
        &mut disk_evaluator,
        &initial,
        &domain,
        &layout,
        &baseline,
        false,
        None,
    )?
    .collect::<std::result::Result<Vec<_>, _>>()?;
    assert!(
        serial
            .iter()
            .all(|run| run.result.metrics.evaluated_rows > 0)
    );
    for workers in worker_counts() {
        let collected = run_batch_components_parallel(
            &cases,
            || disk_evaluator,
            &initial,
            &domain,
            &layout,
            &baseline,
            None,
            workers,
        )?;
        assert_eq!(without_times(&collected.runs?), without_times(&serial));
    }
    Ok(())
}
