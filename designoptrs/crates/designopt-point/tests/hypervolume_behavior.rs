//! Exact Pareto hypervolume and the hypervolume target stop of Pareto search.
//!
//! These tests protect the measure of the union of dominated boxes, its unavailable signal on
//! overflow, its scaling against underflow, and the success signal of a target stop that a final
//! physical check can withdraw.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignBox, Result};
use designopt_point::OptimizationStatus;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::hypervolume::{
    HypervolumeOptions, HypervolumeTarget, pareto_hypervolume, pareto_hypervolume_with_options,
};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Two objectives give the staircase area; dominated rows and rows beyond the reference add nothing.
/// It protects against double counting of overlapping rectangles.
#[test]
fn two_objective_hypervolume_sums_the_covered_rectangles() {
    let reference = array![4.0, 4.0];
    let front = array![[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]];
    assert_eq!(
        pareto_hypervolume(front.view(), reference.view()).unwrap(),
        Some(6.0)
    );
    let extended = array![
        [1.0, 3.0],
        [2.0, 2.0],
        [3.0, 1.0],
        [2.5, 2.5],
        [5.0, 0.0],
        [4.0, 0.0]
    ];
    assert_eq!(
        pareto_hypervolume(extended.view(), reference.view()).unwrap(),
        Some(6.0)
    );
    let empty = Array2::<f64>::zeros((0, 2));
    assert_eq!(
        pareto_hypervolume(empty.view(), reference.view()).unwrap(),
        Some(0.0)
    );
}

/// Slicing gives hand values in three objectives and the exact count of integer grid cells.
/// It protects against a wrong slice order or a lost cross-section in three or four objectives.
#[test]
fn sliced_hypervolume_matches_hand_values_and_grid_counts() {
    let single = array![[0.0, 0.0, 0.0]];
    assert_eq!(
        pareto_hypervolume(single.view(), array![1.0, 2.0, 3.0].view()).unwrap(),
        Some(6.0)
    );
    // Boxes of volume 4 and 2 that share a unit cube.
    let pair = array![[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
    assert_eq!(
        pareto_hypervolume(pair.view(), array![2.0, 2.0, 2.0].view()).unwrap(),
        Some(5.0)
    );
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    for objectives in [3_usize, 4] {
        let rows =
            Array2::from_shape_fn((12, objectives), |_| f64::from(rng.random_range(0_u8..5)));
        let side = 6_usize;
        let reference = Array1::from_elem(objectives, side as f64);
        // A unit cell with integer lower corner z is covered when some row y satisfies y <= z.
        let mut count = 0_usize;
        for cell in 0..side.pow(objectives as u32) {
            let corner: Vec<f64> = (0..objectives)
                .map(|j| ((cell / side.pow(j as u32)) % side) as f64)
                .collect();
            if rows
                .rows()
                .into_iter()
                .any(|row| row.iter().zip(&corner).all(|(y, z)| y <= z))
            {
                count += 1;
            }
        }
        assert_eq!(
            pareto_hypervolume(rows.view(), reference.view()).unwrap(),
            Some(count as f64),
            "{objectives} objectives"
        );
    }
}

/// A hypervolume beyond the floating-point range is unavailable, not infinite or zero. So is a
/// measure whose contribution the scaling loses: the boxes 1e300 by 1e-300 and 1e-300 by 1e300
/// cover about 2, but each small side is about 2^-1993 times the largest distance of its objective.
/// It protects against an overflowed measure that could reach any target, and against a lost
/// contribution reported as a smaller finite measure.
#[test]
fn overflowed_hypervolume_is_unavailable() {
    let wide = array![[0.0, 0.0]];
    assert_eq!(
        pareto_hypervolume(wide.view(), array![1e200, 1e200].view()).unwrap(),
        None
    );
    let distant = array![[-1e308, 0.0]];
    assert_eq!(
        pareto_hypervolume(distant.view(), array![1e308, 1.0].view()).unwrap(),
        None
    );
    let crossed = array![[-1e300, -1e-300], [-1e-300, -1e300]];
    assert_eq!(
        pareto_hypervolume(crossed.view(), array![0.0, 0.0].view()).unwrap(),
        None
    );
}

/// Nonfinite values, a reference of another width, zero objectives, and an invalid target fail.
/// It protects against a measure or a target stop computed from inputs outside the domain.
#[test]
fn invalid_hypervolume_inputs_raise_errors() {
    let rows = array![[0.0, 1.0]];
    assert!(pareto_hypervolume(array![[f64::NAN, 1.0]].view(), array![2.0, 2.0].view()).is_err());
    assert!(pareto_hypervolume(rows.view(), array![2.0].view()).is_err());
    assert!(pareto_hypervolume(rows.view(), array![2.0, f64::INFINITY].view()).is_err());
    assert!(pareto_hypervolume(Array2::<f64>::zeros((1, 0)).view(), array![].view()).is_err());
    for (reference, target) in [
        (array![1.0, 1.0], 0.0),
        (array![1.0, 1.0], -1.0),
        (array![1.0, 1.0], f64::NAN),
        (array![1.0, f64::NAN], 1.0),
        (array![], 1.0),
    ] {
        let target = HypervolumeTarget {
            reference_point: reference,
            target,
        };
        assert!(target.validate().is_err());
    }
}

/// The dominated-row filter keeps the measure and removes contained rows before the slicing, so a
/// contained row with a distance below the normal range no longer makes the value unavailable.
/// It protects the default, which keeps every row, and the filter of contained and equal rows.
#[test]
fn dominated_row_filter_keeps_the_measure() {
    let filter = HypervolumeOptions {
        remove_dominated_rows: true,
        ..Default::default()
    };
    let front = array![[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [2.5, 2.5], [2.0, 2.0]];
    let reference = array![4.0, 4.0];
    assert_eq!(
        pareto_hypervolume_with_options(front.view(), reference.view(), &filter).unwrap(),
        Some(6.0)
    );
    let tiny = array![[-1.0, -1.0], [-1e-310, -1e-310]];
    let origin = array![0.0, 0.0];
    assert_eq!(
        pareto_hypervolume(tiny.view(), origin.view()).unwrap(),
        None
    );
    assert_eq!(
        pareto_hypervolume_with_options(tiny.view(), origin.view(), &filter).unwrap(),
        Some(1.0)
    );
}

/// Top-level slices on three threads give the same value, bit for bit, and the same unavailable
/// signal as the serial slicing, for four and five objectives.
/// It protects against slice volumes added out of order or a lost unavailable slice.
#[test]
fn threaded_slices_keep_the_value_and_the_unavailable_signal() {
    let threads = HypervolumeOptions {
        workers: WorkerCount::new(3).unwrap(),
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    // Both fronts exceed the serial minimum of 2^20 estimated row visits.
    for (rows, objectives) in [(200, 4), (72, 5)] {
        let front = Array2::from_shape_fn((rows, objectives), |_| rng.random_range(0.0..1.0));
        let reference = Array1::from_elem(objectives, 1.5);
        let serial = pareto_hypervolume(front.view(), reference.view()).unwrap();
        assert!(serial.is_some_and(|value| value > 0.0));
        assert_eq!(
            pareto_hypervolume_with_options(front.view(), reference.view(), &threads).unwrap(),
            serial,
            "{objectives} objectives"
        );
    }
    // Thin boxes make the cross-section of the last slice below 1e-3. Its thickness 3e-308 then
    // gives a slice product below the normal range, so the measure is unavailable.
    let mut distances = Array2::from_shape_fn((190, 4), |(_, column)| {
        if column == 3 {
            rng.random_range(0.5..1.5)
        } else {
            rng.random_range(0.001..0.01)
        }
    });
    for column in 0..3 {
        distances[[column, column]] = 1.5;
    }
    distances
        .row_mut(189)
        .assign(&array![0.01, 0.01, 0.01, 3e-308]);
    let front = -distances;
    let origin = Array1::zeros(4);
    assert_eq!(
        pareto_hypervolume(front.view(), origin.view()).unwrap(),
        None
    );
    assert_eq!(
        pareto_hypervolume_with_options(front.view(), origin.view(), &threads).unwrap(),
        None
    );
}

/// The dimension sweep and the contained-row shortcut keep the exact measure of integer fronts,
/// stay within rounding of the default on real fronts, and do not depend on the worker count.
/// A removed staircase term below the normal range makes the swept value unavailable, also when
/// the term rounds to zero.
/// It protects the two optional slicing shortcuts against a lost or doubled staircase term, a
/// wrong cross-section list, threaded slices that read another list than the serial slicing, and
/// a lost positive term that the unavailable rule of the sweep misses.
#[test]
fn optional_slicing_shortcuts_keep_the_measure() {
    let sweep = HypervolumeOptions {
        dimension_sweep: true,
        ..Default::default()
    };
    let contained = HypervolumeOptions {
        remove_contained_section_rows: true,
        ..Default::default()
    };
    let both = HypervolumeOptions {
        dimension_sweep: true,
        remove_contained_section_rows: true,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    // Small integer distances keep every product and sum exact, so all forms agree bit for bit.
    for objectives in [3_usize, 4, 5] {
        let rows =
            Array2::from_shape_fn((40, objectives), |_| f64::from(rng.random_range(0_u8..6)));
        let reference = Array1::from_elem(objectives, 7.0);
        let exact = pareto_hypervolume(rows.view(), reference.view()).unwrap();
        for options in [&sweep, &contained, &both] {
            assert_eq!(
                pareto_hypervolume_with_options(rows.view(), reference.view(), options).unwrap(),
                exact,
                "{objectives} objectives, {options:?}"
            );
        }
    }
    for objectives in [3_usize, 4] {
        let rows = Array2::from_shape_fn((60, objectives), |_| rng.random_range(0.0..1.0));
        let reference = Array1::from_elem(objectives, 1.25);
        let exact = pareto_hypervolume(rows.view(), reference.view())
            .unwrap()
            .unwrap();
        for options in [&sweep, &contained, &both] {
            let value = pareto_hypervolume_with_options(rows.view(), reference.view(), options)
                .unwrap()
                .unwrap();
            assert!((value - exact).abs() <= 1e-12 * exact, "{value} {exact}");
        }
    }
    // Every column maximum is one, so the scaling changes nothing. The third row removes the staircase
    // term MIN_POSITIVE * 2^-53 = 2^-1075 of the first row, a positive area that rounds to zero.
    let thin = array![
        [-f64::MIN_POSITIVE, -1.0, -1.0],
        [-1.0, -(1.0 - 2.0_f64.powi(-53)), -1.0],
        [-1.0, -1.0, -0.5]
    ];
    let origin = Array1::zeros(3);
    assert_eq!(
        pareto_hypervolume_with_options(thin.view(), origin.view(), &sweep).unwrap(),
        None
    );
    // Threaded top-level slices read the same contained lists as the serial slicing.
    let front = Array2::from_shape_fn((200, 4), |_| rng.random_range(0.0..1.0));
    let reference = Array1::from_elem(4, 1.5);
    for options in [contained, both] {
        let threads = HypervolumeOptions {
            workers: WorkerCount::new(3).unwrap(),
            ..options
        };
        assert_eq!(
            pareto_hypervolume_with_options(front.view(), reference.view(), &threads).unwrap(),
            pareto_hypervolume_with_options(front.view(), reference.view(), &options).unwrap()
        );
    }
}

/// A reference point of another width fails at the first evaluated objective vector, also when
/// the physically feasible archive stays empty, so a wrong target costs one objective call.
/// It protects against a wrong target found only after the whole initial population, or never.
#[test]
fn reference_width_fails_at_the_first_objective_vector() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.5], [1.0]];
    let options = ParetoSearchOptions {
        hypervolume_target: Some(HypervolumeTarget {
            reference_point: array![1.1, 1.1, 1.1],
            target: 1.0,
        }),
        ..line_front_options(1.0)
    };
    let mut calls = 0_usize;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls += 1;
        Ok(array![x[0], 1.0 - x[0]])
    };
    let error = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    );
    assert!(error.is_err());
    assert_eq!(calls, 1);
    // Every design violates the constraint, so the archive stays empty.
    let mut calls = 0_usize;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls += 1;
        Ok(array![x[0], 1.0 - x[0]])
    };
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let error = pareto_search_with_domain(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    );
    assert!(error.is_err());
    assert_eq!(calls, 1);
}

/// A thin box keeps its measure when the product of its narrow sides alone would underflow.
/// It protects the power-of-two scaling of each objective.
#[test]
fn thin_box_hypervolume_survives_underflow() {
    let point = array![[0.0, 0.0, 0.0]];
    let value = pareto_hypervolume(point.view(), array![1e-200, 1e-200, 1e200].view())
        .unwrap()
        .unwrap();
    assert!((value - 1e-200).abs() <= 1e-15 * 1e-200, "{value:e}");
}

/// Run a one-coordinate two-objective Pareto search on (x, 1 - x) from three supplied rows.
fn line_front_options(target: f64) -> ParetoSearchOptions {
    ParetoSearchOptions {
        population_size: 3,
        max_iterations: 5,
        max_stall_iterations: 2,
        hypervolume_target: Some(HypervolumeTarget {
            reference_point: array![1.1, 1.1],
            target,
        }),
        ..ParetoSearchOptions::default()
    }
}

/// A target that the initial archive reaches stops the search with a success; an unreachable
/// target leaves the other stops, the archive stall or the iteration limit.
/// It protects the target stop of Pareto search with a free coordinate.
#[test]
fn hypervolume_target_stops_with_a_checked_success() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.5], [1.0]];
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 1.0 - x[0]]) };
    // The initial staircase is 1.1*0.1 + 0.6*0.5 + 0.1*0.5 = 0.46.
    let reached = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &line_front_options(0.4),
        None,
    )
    .unwrap();
    assert_eq!(reached.status, PopulationStop::ObjectiveThreshold);
    assert_eq!(
        reached.public_status(),
        OptimizationStatus::ObjectiveThreshold
    );
    assert!(reached.success);
    assert_eq!(reached.n_iterations, 0);
    assert!((reached.final_hypervolume.unwrap() - 0.46).abs() < 1e-12);
    let unreachable = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &line_front_options(10.0),
        None,
    )
    .unwrap();
    assert!(matches!(
        unreachable.status,
        PopulationStop::ArchiveStall | PopulationStop::MaxIterations
    ));
    // Only the archive stall, the convergence test of the search, is a success here.
    assert_eq!(
        unreachable.success,
        unreachable.status == PopulationStop::ArchiveStall
    );
    assert!(unreachable.final_hypervolume.unwrap() < 10.0);
    assert!(
        unreachable
            .history
            .iter()
            .all(|record| record.hypervolume.is_some())
    );
}

/// The final physical check removes an archive row, so the checked archive no longer reaches the
/// target that stopped the search. It protects against a success claim for unchecked rows.
#[test]
fn final_check_below_the_target_withdraws_the_success() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.5], [1.0]];
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 1.0 - x[0]]) };
    let mut calls = 0;
    // Accept every search observation, then reject the middle row in the final check.
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls += 1;
        let violated = calls > 3 && x[0] == 0.5;
        ConstraintResiduals::new(array![if violated { 1.0 } else { -1.0 }], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = pareto_search_with_domain(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &line_front_options(0.4),
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        result.solver_status,
        FeasiblePopulationStop::ObjectiveThreshold
    );
    assert_eq!(result.archive.len(), 2);
    // The checked staircase is 1.1*0.1 + 0.1*1.0 = 0.21.
    assert!((result.final_hypervolume.unwrap() - 0.21).abs() < 1e-12);
    assert!(!result.success);
    assert_eq!(
        result.public_status(),
        OptimizationStatus::FinalObjectiveThresholdFailed
    );
}
