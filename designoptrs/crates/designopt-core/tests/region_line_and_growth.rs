//! Bounded ray evidence and normalized radial growth preserve source state and geometry conventions.

use designopt_core::{
    DesignBox, DesignOptError, RaySearchStrategy, RegionLineSearchOptions,
    RegionLineSearchTermination, grow_positive_label_region, region_limit_line_search,
};
use ndarray::{Array1, ArrayView2, array};

/// Every strategy brackets both initially true and initially false states, while counters match actual mutable callback work.
#[test]
fn vectorized_ray_strategies_retain_endpoint_states_and_actual_callback_work() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.2], [0.8], [0.4], [0.5]];
    let directions = array![[1.0], [-1.0], [1.0], [0.0]];
    for first_search in [
        RaySearchStrategy::Bracketing,
        RaySearchStrategy::Linear,
        RaySearchStrategy::None,
    ] {
        let mut calls = 0;
        let mut rows = 0;
        let mut criterion = |points: ArrayView2<'_, f64>| {
            calls += 1;
            rows += points.nrows();
            Ok(Array1::from_iter(
                points.column(0).iter().map(|value| *value <= 0.6),
            ))
        };
        let result = region_limit_line_search(
            Some(&mut criterion),
            initial.view(),
            directions.view(),
            &bounds,
            &RegionLineSearchOptions {
                max_iterations: 14,
                first_search,
                tolerance: Some(1e-4),
                retain_history: true,
                batched_first_search: false,
            },
        )
        .unwrap();
        assert_eq!(result.criterion_calls, calls);
        assert_eq!(result.criterion_rows, rows);
        assert_eq!(result.evaluations_per_ray.sum(), rows);
        assert_eq!(result.evaluations_per_ray[3], 2);
        let outside = result.outside_step.unwrap();
        for (row, true_boundary) in [(0, 0.4), (1, 0.2), (2, 0.2)] {
            assert!(result.inside_step[row] <= true_boundary + 1e-15);
            assert!(outside[row] >= true_boundary - 1e-15);
            assert!(outside[row] - result.inside_step[row] <= 1e-4);
            assert_eq!(
                result.termination[row],
                RegionLineSearchTermination::ToleranceReached
            );
        }
        assert!(outside[3].is_nan());
        assert_eq!(
            result.termination[3],
            RegionLineSearchTermination::NoSampledChange
        );
        let history = result.history.unwrap();
        assert_eq!(history.points.nrows(), rows);
        assert_eq!(history.states.len(), rows);
        assert!(
            history
                .points
                .iter()
                .all(|point| *point >= 0.0 && *point <= 1.0)
        );
    }
}

/// The optional batched initial ladder keeps every bracket and stop reason while making fewer criterion calls.
/// Protects the documented tradeoff: the same results for a row-independent criterion, fewer calls, more rows.
#[test]
fn batched_initial_ladder_keeps_brackets_with_fewer_criterion_calls() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let initial = array![[0.1, 0.1], [0.9, 0.5], [0.5, 0.5], [0.2, 0.7]];
    let directions = array![[1.0, 0.5], [-1.0, 0.0], [0.0, 0.0], [0.3, -1.0]];
    for first_search in [
        RaySearchStrategy::Bracketing,
        RaySearchStrategy::Linear,
        RaySearchStrategy::None,
    ] {
        let search = |batched_first_search: bool| {
            let mut criterion = |points: ArrayView2<'_, f64>| {
                Ok(Array1::from_iter(
                    points.rows().into_iter().map(|row| row[0] + row[1] <= 0.9),
                ))
            };
            region_limit_line_search(
                Some(&mut criterion),
                initial.view(),
                directions.view(),
                &bounds,
                &RegionLineSearchOptions {
                    max_iterations: 12,
                    first_search,
                    batched_first_search,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let sequential = search(false);
        let batched = search(true);
        assert_eq!(batched.inside_step, sequential.inside_step);
        assert_eq!(
            batched.outside_step.unwrap().mapv(f64::to_bits),
            sequential.outside_step.unwrap().mapv(f64::to_bits)
        );
        assert_eq!(batched.termination, sequential.termination);
        assert_eq!(batched.box_boundary_probed, sequential.box_boundary_probed);
        assert_eq!(
            batched.refinement_iterations,
            sequential.refinement_iterations
        );
        assert!(batched.criterion_calls <= sequential.criterion_calls);
        assert!(batched.criterion_rows >= sequential.criterion_rows);
        if first_search == RaySearchStrategy::Bracketing {
            assert!(batched.criterion_calls < sequential.criterion_calls);
        }
    }
}

/// Nonfinite face differences fail explicitly. Iteration and precision stops retain their distinct signals.
#[test]
fn ray_limits_report_work_caps_and_reject_nonfinite_face_differences() {
    let huge = DesignBox::new(array![-1e308], array![1e308]).unwrap();
    let box_only = region_limit_line_search(
        None,
        array![[-1e308]].view(),
        array![[1e308]].view(),
        &huge,
        &Default::default(),
    );
    assert!(matches!(box_only, Err(DesignOptError::Numerical(_))));
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut criterion = |points: ArrayView2<'_, f64>| {
        Ok(Array1::from_iter(
            points.column(0).iter().map(|value| *value < 0.3),
        ))
    };
    let limited = region_limit_line_search(
        Some(&mut criterion),
        array![[0.0]].view(),
        array![[1.0]].view(),
        &bounds,
        &RegionLineSearchOptions {
            max_iterations: 1,
            first_search: RaySearchStrategy::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        limited.termination,
        vec![RegionLineSearchTermination::RefinementLimit]
    );
    assert_eq!(limited.refinement_iterations, array![1]);
    let precise = region_limit_line_search(
        Some(&mut criterion),
        array![[0.0]].view(),
        array![[1.0]].view(),
        &bounds,
        &RegionLineSearchOptions {
            max_iterations: 64,
            first_search: RaySearchStrategy::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        precise.termination,
        vec![RegionLineSearchTermination::PrecisionLimit]
    );
}

/// Invalid steps fail before sampling, while malformed callback shapes and callback failures retain separate error categories.
#[test]
fn ray_step_validation_and_callback_failures_do_not_become_region_rejections() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut malformed = |_: ArrayView2<'_, f64>| Ok(Array1::from_elem(0, true));
    assert!(matches!(
        region_limit_line_search(
            Some(&mut malformed),
            array![[0.0]].view(),
            array![[1.0]].view(),
            &bounds,
            &Default::default()
        ),
        Err(DesignOptError::Evaluation(_))
    ));
    let mut failed =
        |_: ArrayView2<'_, f64>| Err(DesignOptError::Numerical("predicate evidence".into()));
    assert!(
        matches!(region_limit_line_search(Some(&mut failed), array![[0.0]].view(), array![[1.0]].view(), &bounds, &Default::default()), Err(DesignOptError::Numerical(message)) if message == "predicate evidence")
    );
    let tiny = DesignBox::new(array![0.0], array![f64::from_bits(1)]).unwrap();
    let mut calls = 0;
    let mut forbidden = |points: ArrayView2<'_, f64>| {
        calls += 1;
        Ok(Array1::from_elem(points.nrows(), true))
    };
    assert!(matches!(
        region_limit_line_search(
            Some(&mut forbidden),
            array![[0.0]].view(),
            array![[1.0]].view(),
            &tiny,
            &Default::default()
        ),
        Err(DesignOptError::Numerical(_))
    ));
    assert_eq!(calls, 0);
}

/// Growth uses L1-normalized directions, keeps fixed coordinates exact, and relabels duplicates from positive proximity.
#[test]
fn positive_region_growth_retains_fixed_coordinates_and_separate_distance_labels() {
    let bounds = DesignBox::new(array![0.0, 0.0, 7.0], array![1.0, 1.0, 7.0]).unwrap();
    let points = array![[0.2, 0.2, 7.0], [0.4, 0.4, 7.0], [0.8, 0.8, 7.0]];
    let result = grow_positive_label_region(
        points.view(),
        array![true, true, false].view(),
        &bounds,
        0.2,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(result.samples.nrows(), 8);
    assert_eq!(
        result.labels,
        array![true, true, true, true, true, false, false, false]
    );
    assert!(result.samples.column(2).iter().all(|value| *value == 7.0));
    assert!((result.samples[(0, 0)] - 0.1).abs() < 1e-15);
    assert_eq!(result.outward_steps, array![0.2, 0.2, 0.2]);
    assert_eq!(result.distance_evaluations, 16);
    let duplicate = array![[0.2, 0.2, 7.0], [0.2, 0.2, 7.0]];
    let zero = grow_positive_label_region(
        duplicate.view(),
        array![true, false].view(),
        &bounds,
        0.0,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(zero.samples.nrows(), 1);
    assert_eq!(zero.labels, array![true]);
}
