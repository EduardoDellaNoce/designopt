//! Hybrid sampling protects accepted-point evidence, fixed dimensions, and finite work signals.

use designopt_core::{
    DesignBox, HitAndRunOptions, HitAndRunTermination, HitAndRunThinning, RaySearchStrategy,
    sample_hit_and_run,
};
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Every returned hybrid state remains accepted with fixed coordinates exact, and predicate counts match actual work.
#[test]
fn hybrid_chain_preserves_region_membership_fixed_coordinates_and_counts() {
    let bounds = DesignBox::new(array![0.0, 2.0], array![1.0, 2.0]).unwrap();
    let mut actual_rows = 0;
    let mut criterion = |points: ArrayView2<'_, f64>| {
        actual_rows += points.nrows();
        Ok(Array1::from_iter(
            points.column(0).iter().map(|value| *value <= 0.6),
        ))
    };
    let options = HitAndRunOptions {
        initial_point: Some(array![0.3, 2.0]),
        burn_in_steps: 3,
        thinning_steps: 2,
        line_search_iterations: 6,
        retain_history: true,
        ..Default::default()
    };
    let result = sample_hit_and_run(
        &bounds,
        20,
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut criterion,
        &options,
    )
    .unwrap();
    assert_eq!(result.termination, HitAndRunTermination::SampleCountReached);
    assert_eq!(result.samples.dim(), (20, 2));
    assert!(
        result
            .samples
            .column(0)
            .iter()
            .all(|value| *value >= 0.0 && *value <= 0.6)
    );
    assert!(result.samples.column(1).iter().all(|value| *value == 2.0));
    assert_eq!(result.evaluations, actual_rows);
    assert_eq!(result.transitions, 43);
    let history = result.history.unwrap();
    assert_eq!(history.evaluated_points.nrows(), result.evaluations);
    assert_eq!(history.transitions.len(), result.transitions);
}

/// Failed bounded initialization is an ordinary signal that does not claim an empty region.
#[test]
fn hybrid_initialization_failure_does_not_claim_an_empty_region() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut reject = |points: ArrayView2<'_, f64>| Ok(Array1::from_elem(points.nrows(), false));
    let options = HitAndRunOptions {
        initial_random_draws: 2,
        initial_line_scans: 2,
        initial_line_scan_grid_points: 3,
        ..Default::default()
    };
    let failed = sample_hit_and_run(
        &bounds,
        3,
        &mut ChaCha8Rng::seed_from_u64(11),
        &mut reject,
        &options,
    )
    .unwrap();
    assert_eq!(
        failed.termination,
        HitAndRunTermination::InitializationFailed
    );
    assert_eq!(failed.samples.nrows(), 0);
    assert!(failed.current_point.is_none());
    let fixed = DesignBox::new(array![2.0], array![2.0]).unwrap();
    let mut accept = |points: ArrayView2<'_, f64>| Ok(Array1::from_elem(points.nrows(), true));
    let repeated = sample_hit_and_run(
        &fixed,
        4,
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut accept,
        &options,
    )
    .unwrap();
    assert_eq!(
        repeated.termination,
        HitAndRunTermination::SampleCountReached
    );
    assert_eq!(repeated.evaluations, 1);
    assert!(repeated.samples.iter().all(|value| *value == 2.0));
}

/// Endpoint-only probing may miss a hole, but final proposal checks preserve accepted states.
#[test]
fn nonconvex_holes_stay_rejected_by_the_final_proposal_check() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut criterion = |points: ArrayView2<'_, f64>| {
        Ok(Array1::from_iter(
            points
                .column(0)
                .iter()
                .map(|value| *value <= 0.2 || *value >= 0.8),
        ))
    };
    let options = HitAndRunOptions {
        initial_point: Some(array![0.1]),
        burn_in_steps: 0,
        thinning_steps: 1,
        thinning_criterion: HitAndRunThinning::Last,
        ball_walk_probability: 0.0,
        line_search_first_search: RaySearchStrategy::None,
        line_search_iterations: 1,
        ..Default::default()
    };
    let result = sample_hit_and_run(
        &bounds,
        20,
        &mut ChaCha8Rng::seed_from_u64(9),
        &mut criterion,
        &options,
    )
    .unwrap();
    assert_eq!(result.termination, HitAndRunTermination::SampleCountReached);
    assert_eq!(result.samples.nrows(), 20);
    assert_eq!(result.transitions, 20);
    assert!(
        result
            .samples
            .iter()
            .all(|value| *value <= 0.2 || *value >= 0.8)
    );
    assert!(result.accepted_transitions < result.transitions);
    assert!(result.current_point.is_some());
}

/// The two rays of a directional move share predicate calls, and the optional batched initial ladder keeps every sample.
/// Protects against one predicate call per ray probe, and against an initial-ladder option that changes returned rows.
#[test]
fn directional_ray_probes_share_calls_and_the_batched_ladder_keeps_samples() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let sample = |batched: bool| {
        let mut calls = 0;
        let mut rows = 0;
        let mut criterion = |points: ArrayView2<'_, f64>| {
            calls += 1;
            rows += points.nrows();
            Ok(Array1::from_iter(points.rows().into_iter().map(|row| {
                (row[0] - 0.5).powi(2) + (row[1] - 0.5).powi(2) <= 0.16
            })))
        };
        let options = HitAndRunOptions {
            burn_in_steps: 4,
            thinning_steps: 2,
            ball_walk_probability: 0.0,
            line_search_batched_first_search: batched,
            ..Default::default()
        };
        let result = sample_hit_and_run(
            &bounds,
            15,
            &mut ChaCha8Rng::seed_from_u64(5),
            &mut criterion,
            &options,
        )
        .unwrap();
        assert_eq!(result.calls, calls);
        assert_eq!(result.evaluations, rows);
        result
    };
    let sequential = sample(false);
    let batched = sample(true);
    // Shared calls hold the probes of both rays, so calls are fewer than evaluated rows.
    assert!(sequential.calls < sequential.evaluations);
    assert_eq!(batched.samples, sequential.samples);
    assert!(batched.calls < sequential.calls);
    assert!(batched.evaluations >= sequential.evaluations);
}
