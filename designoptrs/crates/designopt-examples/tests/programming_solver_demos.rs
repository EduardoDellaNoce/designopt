//! Behavior tests of the programming demos: each default run reaches its hand-derived reference, and each
//! experiment shows its documented effect.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::point_lessons::PointRunSummary;
use designopt_examples::programming_solver_demos::{
    LinearProgrammingDemoOptions, MovingAsymptotesDemoOptions, QuadraticProgrammingDemoOptions,
    SequentialLinearProgrammingDemoOptions, SequentialQuadraticProgrammingDemoOptions,
    first_step_length, linear_programming_demo, moving_asymptotes_demo, quadratic_programming_demo,
    sequential_linear_programming_demo, sequential_quadratic_programming_demo,
};

/// Assert that a check reached its reference: distance and objective error at most `1e-6`, and a useful
/// completion.
fn assert_reaches_reference(summary: &PointRunSummary) {
    let method = &summary.run.method;
    assert!(
        summary.reference_distance.is_some_and(|d| d <= 1e-6),
        "{method}: {summary:?}"
    );
    assert!(
        summary.objective_error.is_some_and(|e| e <= 1e-6),
        "{method}: {summary:?}"
    );
    assert!(summary.useful_completion, "{method}: {summary:?}");
}

/// The five default demos reach their hand-derived references, and the linear program finds the analytical
/// multipliers.
///
/// Fixture: the five demo functions with their defaults. Expected: the LP and SLP runs reach `[4, 8]` with -760,
/// both QP routes and SQP reach `[2/3, 4/3]` with `-74/9`, and MMA reaches `[4/3, 2/3]` with `17/9`, each within
/// `1e-6` in distance and objective error and as a useful completion; the LP multipliers of the three inequalities
/// are `[0, 110/3, 20/3]` (absolute `1e-8`).
///
/// Regression: a demo that drifts from its hand-derived reference, or a check that rejects a correct solve.
#[test]
fn programming_demos_reach_their_worked_references() {
    let linear = linear_programming_demo(&LinearProgrammingDemoOptions::default()).unwrap();
    assert_reaches_reference(&linear.summary);
    let multipliers = &linear
        .result
        .solver_result
        .as_ref()
        .unwrap()
        .inequality_multipliers;
    for (value, expected) in multipliers.iter().zip([0.0, 110.0 / 3.0, 20.0 / 3.0]) {
        assert!((value - expected).abs() <= 1e-8, "{multipliers}");
    }
    let (callback, coefficient) =
        quadratic_programming_demo(&QuadraticProgrammingDemoOptions::default()).unwrap();
    assert_reaches_reference(&callback.summary);
    assert_reaches_reference(&coefficient.summary);
    let slp =
        sequential_linear_programming_demo(&SequentialLinearProgrammingDemoOptions::default())
            .unwrap();
    assert_reaches_reference(&slp.summary);
    let sqp = sequential_quadratic_programming_demo(
        &SequentialQuadraticProgrammingDemoOptions::default(),
    )
    .unwrap();
    assert_reaches_reference(&sqp.summary);
    let mma = moving_asymptotes_demo(&MovingAsymptotesDemoOptions::default()).unwrap();
    assert_reaches_reference(&mma.summary);
}

/// Each experiment of the lesson shows its documented effect.
///
/// Fixture: the experiment calls of the lesson binary. Expected: one simplex pivot ends with `max_iterations` at a
/// feasible design that is not a useful completion; the SLP move limit 2 needs fewer iterations than 0.5; the
/// finite-difference SQP Hessian evaluates more Hessians than the BFGS run, and both runs are useful completions;
/// the MMA initial fraction 0.1 takes a shorter first step than 1. Counts come from `EvaluationCounts`.
///
/// Regression: an experiment that no longer teaches its claim, or a stopped run reported as complete.
#[test]
fn programming_experiments_show_their_documented_effects() {
    let one_pivot = linear_programming_demo(&LinearProgrammingDemoOptions {
        max_iterations: 1,
        ..Default::default()
    })
    .unwrap()
    .summary;
    assert_eq!(one_pivot.termination_reason, "max_iterations");
    assert_eq!(one_pivot.feasible, Some(true));
    assert!(!one_pivot.useful_completion);

    let slp =
        sequential_linear_programming_demo(&SequentialLinearProgrammingDemoOptions::default())
            .unwrap();
    let slp_large = sequential_linear_programming_demo(&SequentialLinearProgrammingDemoOptions {
        move_limit: 2.0,
        ..Default::default()
    })
    .unwrap();
    assert!(
        slp_large.summary.run.n_iterations < slp.summary.run.n_iterations,
        "{} instead of {}",
        slp_large.summary.run.n_iterations,
        slp.summary.run.n_iterations
    );

    let bfgs = sequential_quadratic_programming_demo(
        &SequentialQuadraticProgrammingDemoOptions::default(),
    )
    .unwrap();
    let difference =
        sequential_quadratic_programming_demo(&SequentialQuadraticProgrammingDemoOptions {
            use_bfgs: false,
            ..Default::default()
        })
        .unwrap();
    assert!(bfgs.result.counts.hessian < difference.result.counts.hessian);
    assert!(bfgs.summary.useful_completion && difference.summary.useful_completion);

    let mma = moving_asymptotes_demo(&MovingAsymptotesDemoOptions::default()).unwrap();
    let mma_close = moving_asymptotes_demo(&MovingAsymptotesDemoOptions {
        initial_asymptote_fraction: 0.1,
        ..Default::default()
    })
    .unwrap();
    let (close, far) = (
        first_step_length(&mma_close.summary).unwrap(),
        first_step_length(&mma.summary).unwrap(),
    );
    assert!(close < far, "{close} instead of {far}");
}
