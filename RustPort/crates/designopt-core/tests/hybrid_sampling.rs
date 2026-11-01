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
        max_evaluations: Some(5000),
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

/// Failed bounded initialization and exhausted predicate budgets return distinct ordinary signals.
#[test]
fn hybrid_initialization_failures_and_budget_stops_do_not_claim_an_empty_region() {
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
    let limited = HitAndRunOptions {
        max_evaluations: Some(1),
        ..options
    };
    let stopped = sample_hit_and_run(
        &bounds,
        3,
        &mut ChaCha8Rng::seed_from_u64(11),
        &mut reject,
        &limited,
    )
    .unwrap();
    assert_eq!(
        stopped.termination,
        HitAndRunTermination::EvaluationBudgetExhausted
    );
    assert_eq!(stopped.evaluations, 1);
    let truncated_scan = HitAndRunOptions {
        initial_random_draws: 2,
        initial_line_scans: 1,
        initial_line_scan_grid_points: 3,
        max_evaluations: Some(5),
        ..Default::default()
    };
    let truncated = sample_hit_and_run(
        &bounds,
        1,
        &mut ChaCha8Rng::seed_from_u64(11),
        &mut reject,
        &truncated_scan,
    )
    .unwrap();
    assert_eq!(
        truncated.termination,
        HitAndRunTermination::EvaluationBudgetExhausted
    );
    assert_eq!(truncated.evaluations, 5);
    let fixed = DesignBox::new(array![2.0], array![2.0]).unwrap();
    let mut accept = |points: ArrayView2<'_, f64>| Ok(Array1::from_elem(points.nrows(), true));
    let repeated = sample_hit_and_run(
        &fixed,
        4,
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut accept,
        &limited,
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
fn nonconvex_holes_stay_rejected_and_budget_stops_keep_only_complete_samples() {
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
        max_evaluations: Some(11),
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
    assert_eq!(
        result.termination,
        HitAndRunTermination::EvaluationBudgetExhausted
    );
    assert_eq!(result.samples.nrows(), 3);
    assert_eq!(result.transitions, 3);
    assert_eq!(result.evaluations, 11);
    assert!(
        result
            .samples
            .iter()
            .all(|value| *value <= 0.2 || *value >= 0.8)
    );
    assert!(result.accepted_transitions < result.transitions);
    assert!(result.current_point.is_some());
}
