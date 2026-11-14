//! Protect feasibility-first actual residual ordering, raw infinity rejection, and shared total rows.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::{
    ConstrainedPatternSearchOptions, OptimizationStatus, PatternSearchOptions,
    pattern_search_with_constraints,
};
use ndarray::{Array1, ArrayView1, array};

/// Physical feasibility wins even when the objective increases from its infeasible optimum.
#[test]
fn physical_feasibility_precedes_objective_improvement() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut objective_calls = 0;
    let mut constraint_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_calls += 1;
        Ok((x[0] + 1.0).powi(2))
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        constraint_calls += 1;
        ConstraintResiduals::new(array![0.25 - x[0]], Array1::zeros(0))
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = pattern_search_with_constraints(
        &mut objective,
        array![-1.0].view(),
        &bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            skip_ruled_out_constraints: false,
            search: PatternSearchOptions {
                max_iterations: 200,
                initial_mesh_size: 0.25,
                mesh_tolerance: 1e-7,
                ..Default::default()
            },
        },
        None,
    )?;
    assert!(
        result.success && result.feasible == Some(true),
        "{:?}: {}",
        result.status,
        result.message
    );
    assert!(result.point[0] >= 0.25 - 1e-6 && result.point[0] < 0.251);
    assert!(result.objective_value.unwrap() > result.initial_objective_value.unwrap());
    assert!(result.final_constraints.as_ref().unwrap().inequality[0] <= 1e-6);
    assert_eq!(result.counts.objective, objective_calls);
    assert_eq!(result.counts.constraints, constraint_calls);
    assert_eq!(objective_calls, constraint_calls);
    Ok(())
}

/// Complete polls rank summed source-tolerance excess, preserving inactive signed infinity.
#[test]
fn complete_poll_ranks_the_sum_of_actual_tolerance_adjusted_residuals() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut objective = |_x: ArrayView1<'_, f64>| Ok(0.0);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        let inequality = if x[0] < 0.0 {
            array![8.0, f64::NEG_INFINITY]
        } else if x[0] > 0.0 {
            array![5.0, 6.0]
        } else {
            array![10.0, 10.0]
        };
        ConstraintResiduals::new(inequality, array![1.0])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::new(array![1.0, 2.0], array![0.5])?,
    )?
    .with_rejection();
    let result = pattern_search_with_constraints(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            skip_ruled_out_constraints: false,
            search: PatternSearchOptions {
                max_iterations: 1,
                complete_poll: true,
                ..Default::default()
            },
        },
        None,
    )?;
    assert_eq!(result.point, array![-0.2]);
    assert_eq!(result.violation, Some(7.5));
    assert_eq!(
        result.final_constraints.as_ref().unwrap().inequality[1],
        f64::NEG_INFINITY
    );
    assert_eq!(result.history[0].poll_evaluations[0].violation, Some(7.5));
    assert_eq!(result.history[0].poll_evaluations[1].violation, Some(8.5));
    assert!(!result.success && result.feasible == Some(false));
    Ok(())
}

/// Objective rejection has its own status; only residual rejection makes the physical witness infeasible.
#[test]
fn objective_rejection_stays_separate_from_physical_infeasibility() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    for rejection in 0..4 {
        let mut objective =
            |_x: ArrayView1<'_, f64>| Ok(if rejection == 0 { f64::INFINITY } else { 0.0 });
        let mut residuals = |_x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(
                array![if rejection == 1 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }],
                if rejection == 2 {
                    array![f64::INFINITY]
                } else if rejection == 3 {
                    array![f64::NEG_INFINITY]
                } else {
                    Array1::zeros(0)
                },
            )
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, usize::from(rejection >= 2), 0.0)?,
        )?
        .with_rejection();
        let result = pattern_search_with_constraints(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                skip_ruled_out_constraints: false,
                search: PatternSearchOptions {
                    mesh_tolerance: 0.1,
                    ..Default::default()
                },
            },
            None,
        )?;
        assert_eq!(
            result.solver_status,
            if rejection == 0 {
                OptimizationStatus::Converged
            } else {
                OptimizationStatus::Infeasible
            }
        );
        assert_eq!(
            result.status,
            if rejection == 0 {
                OptimizationStatus::RejectedDesign
            } else {
                OptimizationStatus::Infeasible
            }
        );
        assert!(!result.success);
        assert_eq!(result.feasible, Some(rejection == 0));
        assert_eq!(result.violation, Some(f64::INFINITY));
        assert_eq!(result.rejected_evaluations, 3);
        assert!(result.final_constraints.is_some());
    }
    Ok(())
}

/// Total rows preserve objective work on later residual denial and cannot contract an incomplete poll.
#[test]
fn total_rows_preserve_unavailable_initial_data_and_incomplete_poll_evidence() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    for (cap, expected_objectives, expected_constraints, polls, evaluated) in [
        (0, 0, 0, 0, 0),
        (1, 1, 0, 0, 0),
        (2, 1, 1, 0, 0),
        (3, 2, 1, 1, 0),
        (4, 2, 2, 1, 1),
        (5, 3, 2, 1, 1),
    ] {
        let mut objectives = 0;
        let mut constraints_count = 0;
        let mut observed = 0;
        let mut objective = |_x: ArrayView1<'_, f64>| {
            objectives += 1;
            Ok(0.0)
        };
        let mut residuals = |_x: ArrayView1<'_, f64>| {
            constraints_count += 1;
            ConstraintResiduals::new(array![1.0], Array1::zeros(0))
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
        let mut progress = |record: &designopt_point::ConstrainedPatternSearchIteration| {
            observed += 1;
            assert!(!record.poll_complete);
            assert_eq!(record.n_poll_evaluations, evaluated);
            false
        };
        let result = pattern_search_with_constraints(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                skip_ruled_out_constraints: false,
                search: PatternSearchOptions {
                    max_evaluations: Some(cap),
                    complete_poll: true,
                    retain_history: false,
                    mesh_tolerance: 0.1,
                    ..Default::default()
                },
            },
            Some(&mut progress),
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.feasible, (expected_constraints > 0).then_some(false));
        assert_eq!(objectives, expected_objectives);
        assert_eq!(constraints_count, expected_constraints);
        assert_eq!(result.counts.objective, expected_objectives);
        assert_eq!(result.counts.constraints, expected_constraints);
        assert_eq!(result.counts.objective_batches, expected_objectives);
        assert_eq!(result.counts.constraint_batches, expected_constraints);
        assert_eq!(result.final_mesh_size, 0.1);
        assert!(result.history.is_empty());
        assert_eq!(observed, polls);
        assert_eq!(result.final_constraints.is_some(), expected_constraints > 0);
        assert_eq!(result.objective_value.is_some(), expected_constraints > 0);
    }
    Ok(())
}

/// A denied later trial cannot borrow the last rejected trial's verdict for the retained observation.
#[test]
fn denied_trial_keeps_the_accepted_constraint_witness() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut residual_calls = 0;
    let mut residuals = |_: ArrayView1<'_, f64>| {
        residual_calls += 1;
        ConstraintResiduals::new(
            array![if residual_calls == 1 { -1.0 } else { 1.0 }],
            array![],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let result = pattern_search_with_constraints(
        &mut |point: ArrayView1<'_, f64>| Ok(point[0].powi(2)),
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            skip_ruled_out_constraints: false,
            search: PatternSearchOptions {
                max_evaluations: Some(5),
                complete_poll: true,
                ..Default::default()
            },
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.objective_value, Some(0.0));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.0]);
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.counts.constraints, 2);
    assert!(!result.success);
    Ok(())
}

/// An unevaluated bounded starting point supplies no feasibility verdict.
#[test]
fn denied_unconstrained_initial_observation_has_unavailable_feasibility() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let result = designopt_point::pattern_search(
        &mut |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("denied initial objective ran") },
        array![0.0].view(),
        &bounds,
        &PatternSearchOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.feasible, None);
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.solver_status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.total(), 0);
    Ok(())
}

/// Model/work failures propagate as errors and never become finite penalty scores or success.
#[test]
fn physical_callback_failure_is_not_replaced_by_a_numerical_merit() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut objective = |_x: ArrayView1<'_, f64>| Ok(0.0);
    let mut residuals =
        |_x: ArrayView1<'_, f64>| Err(DesignOptError::Evaluation("physical work limit".into()));
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let result = pattern_search_with_constraints(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions::default(),
        None,
    );
    assert!(
        matches!(result,Err(DesignOptError::Evaluation(message)) if message=="physical work limit")
    );
    Ok(())
}

/// Skipping the constraint rows of ruled-out candidates keeps the polled path and saves rows.
///
/// Protects `skip_ruled_out_constraints`: the same selected designs, status, and objective work,
/// fewer constraint rows, and poll records without residuals for the skipped candidates.
#[test]
fn ruled_out_candidates_skip_only_their_constraint_rows() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let run = |skip: bool| -> Result<_> {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2) + (x[1] - 0.4).powi(2));
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![x[0] + x[1] - 0.5], Array1::zeros(0))
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        pattern_search_with_constraints(
            &mut objective,
            array![0.0, 0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                search: PatternSearchOptions {
                    complete_poll: true,
                    mesh_tolerance: 1e-4,
                    ..Default::default()
                },
                skip_ruled_out_constraints: skip,
            },
            None,
        )
    };
    let full = run(false)?;
    let skipped = run(true)?;
    assert_eq!(full.point, skipped.point);
    assert_eq!(full.status, skipped.status);
    assert_eq!(full.n_iterations, skipped.n_iterations);
    assert_eq!(full.counts.objective, skipped.counts.objective);
    assert!(skipped.counts.constraints < full.counts.constraints);
    let records = skipped
        .history
        .iter()
        .flat_map(|record| &record.poll_evaluations);
    let without_residuals = records
        .filter(|record| record.constraints.is_none())
        .inspect(|record| assert!(record.violation.is_none() && record.feasible.is_none()))
        .count();
    assert_eq!(
        without_residuals,
        full.counts.constraints - skipped.counts.constraints
    );
    Ok(())
}
