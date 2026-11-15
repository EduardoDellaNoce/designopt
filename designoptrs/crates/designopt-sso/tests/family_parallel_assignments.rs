//! Protect the parallel box-family traversal and the per-assignment random streams.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::family::*;
use ndarray::{ArrayView1, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

/// Return five overlapping two-coordinate product boxes. Neighbors intersect; distant products do not.
fn product_boxes() -> Result<Vec<DesignBox>> {
    (0..5)
        .map(|index| {
            let shift = 0.2 * index as f64;
            DesignBox::new(array![shift, 0.0], array![shift + 0.5, 1.0])
        })
        .collect()
}

/// Return the group count plus the squared distance of every group design from (0.45, 0.8).
fn family_cost(point: ArrayView1<'_, f64>, assignment: &AssignmentScheme) -> Result<f64> {
    let distance = point
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let target = if index % 2 == 0 { 0.45 } else { 0.8 };
            (value - target).powi(2)
        })
        .sum::<f64>();
    Ok(assignment.number_of_groups() as f64 + distance)
}

/// Return one inequality per group design: x + y <= 1.2.
fn group_constraint(design: ArrayView1<'_, f64>) -> Result<Vec<f64>> {
    Ok(vec![design[0] + design[1] - 1.2])
}

/// Serialize a family result without its wall times, which depend on processor load.
fn without_times(result: &impl Serialize) -> serde_json::Value {
    fn strip(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(entries) => {
                entries.remove("elapsed_seconds");
                entries.values_mut().for_each(strip);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(result).expect("family results serialize");
    strip(&mut value);
    value
}

/// Run the serial traversal with box geometry and the same models as the parallel traversal.
fn serial_box_family(
    boxes: &[DesignBox],
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut ChaCha8Rng,
) -> Result<FamilyOptimizationResult> {
    let mut constraint = group_constraint;
    optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes,
            coordinates: &[0, 1],
        },
        assignments,
        options,
        rng,
        family_cost,
        Some(&mut constraint),
        None,
        &mut FamilyExecution::default(),
    )
}

/// Run the parallel traversal with `workers` threads and the thread-safe forms of the same models.
fn parallel_box_family(
    boxes: &[DesignBox],
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    workers: usize,
) -> Result<FamilyOptimizationResult> {
    optimize_box_product_family_parallel(
        boxes,
        &[0, 1],
        assignments,
        &FamilyOptimizationOptions {
            workers: WorkerCount::new(workers).expect("positive count"),
            ..options.clone()
        },
        &family_cost,
        Some(&group_constraint),
        &ParallelFamilyExecution::default(),
    )
}

/// Regression: a parallel traversal that recorded candidates in completion order, solved entries past
/// the budget, or shared a generator between solves would change the best design, the candidates, the
/// summaries, or the counters of the serial traversal.
#[test]
fn parallel_box_family_equals_the_serial_traversal_for_one_and_three_workers()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let boxes = product_boxes()?;
    let sequential = FamilyOptimizationOptions::default();
    let budgeted = FamilyOptimizationOptions {
        evaluation_budget: Some(20),
        ..FamilyOptimizationOptions::default()
    };
    let random = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            method: ContinuousSearchMethod::DifferentialEvolution,
            maximum_iterations: 4,
            maximum_evaluations: Some(40),
            ..ContinuousSearchOptions::default()
        },
        assignment_streams: AssignmentStreams::PerAssignment { seed: 9 },
        ..FamilyOptimizationOptions::default()
    };
    // An explicit list with a repeated assignment exercises the reuse of earlier answers.
    let repeated = vec![
        AssignmentScheme::new(vec![0, 0, 1, 1, 2])?,
        AssignmentScheme::new(vec![0, 1, 2, 3, 4])?,
        AssignmentScheme::new(vec![0, 0, 1, 1, 2])?,
        AssignmentScheme::new(vec![0, 0, 0, 0, 0])?,
    ];
    for (options, assignments) in [
        (&sequential, None),
        (&budgeted, None),
        (&random, None),
        (&random, Some(repeated.as_slice())),
    ] {
        let serial = serial_box_family(
            &boxes,
            assignments,
            options,
            &mut ChaCha8Rng::seed_from_u64(1),
        )?;
        assert!(serial.best.is_some());
        for workers in [1, 3] {
            let parallel = parallel_box_family(&boxes, assignments, options, workers)?;
            assert_eq!(without_times(&parallel), without_times(&serial));
        }
    }
    let capped = parallel_box_family(&boxes, None, &budgeted, 3)?;
    assert_eq!(capped.termination, FamilyTermination::AssignmentLimit);
    assert_eq!(capped.processed_assignments, 20);
    Ok(())
}

/// Regression: per-assignment streams that still drew from the caller generator would make each solve
/// depend on the draws of earlier solves. A drawing method without them in the parallel traversal, or
/// several workers in the serial traversal, must be an input error rather than a silent serial run.
#[test]
fn per_assignment_streams_leave_the_caller_generator_unchanged_and_shared_streams_are_rejected()
-> Result<()> {
    let boxes = product_boxes()?;
    let random = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            method: ContinuousSearchMethod::DifferentialEvolution,
            maximum_iterations: 4,
            maximum_evaluations: Some(40),
            ..ContinuousSearchOptions::default()
        },
        assignment_streams: AssignmentStreams::PerAssignment { seed: 9 },
        ..FamilyOptimizationOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let expected = ChaCha8Rng::seed_from_u64(4).random::<u64>();
    serial_box_family(&boxes, None, &random, &mut rng)?;
    assert_eq!(rng.random::<u64>(), expected);
    let shared = FamilyOptimizationOptions {
        assignment_streams: AssignmentStreams::Shared,
        ..random.clone()
    };
    for workers in [1, 3] {
        assert!(matches!(
            parallel_box_family(&boxes, None, &shared, workers),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let threaded = FamilyOptimizationOptions {
        workers: WorkerCount::new(3).expect("positive count"),
        ..FamilyOptimizationOptions::default()
    };
    assert!(matches!(
        serial_box_family(&boxes, None, &threaded, &mut rng),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}
