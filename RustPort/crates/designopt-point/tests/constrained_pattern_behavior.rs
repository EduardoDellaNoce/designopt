//! Protect feasibility-first actual residual ordering, raw infinity rejection, and separate caps.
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
            search: PatternSearchOptions {
                max_iterations: 200,
                initial_mesh_size: 0.25,
                mesh_tolerance: 1e-7,
                ..Default::default()
            },
            ..Default::default()
        },
        None,
    )?;
    assert!(
        result.success && result.feasible,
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
    )?;
    let result = pattern_search_with_constraints(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            search: PatternSearchOptions {
                max_iterations: 1,
                complete_poll: true,
                ..Default::default()
            },
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.point, array![-0.2]);
    assert_eq!(result.violation, Some(7.5));
    assert_eq!(
        result.final_constraints.as_ref().unwrap().inequality[1],
        f64::NEG_INFINITY
    );
    assert_eq!(result.history[0].poll_evaluations[0].violation, 7.5);
    assert_eq!(result.history[0].poll_evaluations[1].violation, 8.5);
    assert!(!result.success && !result.feasible);
    Ok(())
}

/// Positive infinity in either physical model remains rejection despite geometric mesh convergence.
#[test]
fn rejected_objective_or_residual_never_becomes_physical_feasibility() -> Result<()> {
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
        )?;
        let result = pattern_search_with_constraints(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                search: PatternSearchOptions {
                    mesh_tolerance: 0.1,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged);
        assert!(!result.success && !result.feasible);
        assert_eq!(result.violation, Some(f64::INFINITY));
        assert_eq!(result.rejected_evaluations, 3);
        assert!(result.final_constraints.is_some());
    }
    Ok(())
}

/// Either cap can block a paired evaluation; an incomplete poll cannot contract or converge.
#[test]
fn separate_caps_preserve_unavailable_initial_data_and_incomplete_poll_evidence() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    for (objective_cap, constraint_cap, expected) in [
        (Some(0), None, 0),
        (Some(100), Some(0), 0),
        (Some(2), Some(100), 2),
        (Some(100), Some(2), 2),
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
            assert_eq!(record.n_poll_evaluations, 1);
            false
        };
        let result = pattern_search_with_constraints(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &ConstrainedPatternSearchOptions {
                search: PatternSearchOptions {
                    max_evaluations: objective_cap,
                    complete_poll: true,
                    retain_history: false,
                    mesh_tolerance: 0.1,
                    ..Default::default()
                },
                max_constraint_evaluations: constraint_cap,
            },
            Some(&mut progress),
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && !result.feasible);
        assert_eq!(objectives, expected);
        assert_eq!(constraints_count, expected);
        assert_eq!(result.counts.objective, expected);
        assert_eq!(result.counts.constraints, expected);
        assert_eq!(result.final_mesh_size, 0.1);
        assert!(result.history.is_empty());
        assert_eq!(observed, usize::from(expected > 0));
        assert_eq!(result.final_constraints.is_some(), expected > 0);
        assert_eq!(result.objective_value.is_some(), expected > 0);
    }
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
