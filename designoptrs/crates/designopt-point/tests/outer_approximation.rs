//! Test outer approximation certificates, assignment changes and local evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::mixed_integer_nonlinear;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    NonlinearConstraints,
};
use designopt_point::outer_approximation::{
    OuterApproximationIteration, OuterApproximationOptions, outer_approximation,
    outer_approximation_with_callbacks,
};
use designopt_point::programming::LinearConstraints;
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};

/// Tangent cuts must preserve the integer slices and close the reference gap.
#[test]
fn quarter_disk_has_a_checked_master_bound() -> Result<()> {
    let reference = mixed_integer_nonlinear()?;
    let data = &reference.problem;
    for solver in [
        PointSolver::Sqp(Default::default()),
        PointSolver::InteriorPoint(Default::default()),
    ] {
        let mut cost = |x: ArrayView1<'_, f64>| data.objective(x);
        let mut rows = |x: ArrayView1<'_, f64>| data.evaluate_constraints(x);
        let mut source =
            NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut problem =
            PointProblem::new(&mut cost, data.bounds.clone(), data.initial_design.view());
        problem.integer_variables = data.integer_variables.clone();
        problem.constraints = Some(&mut source);
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0, -1.0]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[2.0 * x[0], 2.0 * x[1]]],
                equality: Array2::zeros((0, 2)),
            })
        };
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        };
        let options = OuterApproximationOptions {
            assume_convex: true,
            local_solver: Box::new(solver),
            ..Default::default()
        };
        let result =
            outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
        assert_eq!(
            result.status,
            OptimizationStatus::Optimal,
            "{}",
            result.message
        );
        assert!(result.success);
        assert_eq!(result.point[0], reference.design[0]);
        assert!((result.objective_value.unwrap() - reference.value).abs() <= options.absolute_gap);
        assert!(result.lower_bound.unwrap() <= reference.value);
        assert!(result.absolute_gap.unwrap() <= options.absolute_gap);
        assert_eq!(
            result.counts.subproblems,
            result.local_runs.len() + result.n_iterations
        );
        assert!(
            result
                .local_runs
                .iter()
                .all(|r| r.start[0] == r.result.point[0])
        );
    }
    Ok(())
}

/// A small master estimate allows only a local claim if any assumption is missing.
#[test]
fn unchecked_master_needs_independent_stationarity() -> Result<()> {
    for missing in ["convexity", "gradient", "jacobian"] {
        let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0]);
        let mut rows =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] * x[0] - 9.0], array![]);
        let mut source =
            NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let bounds = PointBounds::new(array![0.0], array![3.0])?;
        let mut problem = PointProblem::new(&mut cost, bounds, array![0.0].view());
        problem.integer_variables = vec![0];
        problem.constraints = Some(&mut source);
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[2.0 * x[0]]],
                equality: Array2::zeros((0, 1)),
            })
        };
        let mut callbacks = ConstrainedCallbacks::default();
        if missing != "gradient" {
            callbacks.gradient = Some(&mut gradient);
        }
        if missing != "jacobian" {
            callbacks.jacobian = Some(&mut jacobian);
        }
        let options = OuterApproximationOptions {
            assume_convex: missing != "convexity",
            ..Default::default()
        };
        let result =
            outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "{missing}: {}",
            result.message
        );
        assert_eq!(result.point, array![3.0]);
        assert!(result.stationarity_evidence.unwrap().stationary);
        assert_eq!(result.lower_bound, None);
        assert_eq!(result.absolute_gap, None);
        assert_eq!(result.relative_gap, None);
        assert!(result.heuristic_gap.unwrap() <= options.absolute_gap);
    }
    Ok(())
}

/// Both signs of an equality matter. A half-unit allowance admits two assignments.
#[test]
fn feasibility_search_keeps_the_original_tolerance() -> Result<()> {
    use OptimizationStatus::*;
    for (assume_convex, tolerance, expected) in [
        (true, 0.0, Infeasible),
        (false, 0.0, Stalled),
        (true, 0.5, Optimal),
    ] {
        let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
        let mut rows =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 1.5]);
        let mut source =
            NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(0, 1, tolerance)?)?;
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::new(array![0.0], array![3.0])?,
            array![0.0].view(),
        );
        problem.constraints = Some(&mut source);
        problem.integer_variables = vec![0];
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.0]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: Array2::zeros((0, 1)),
                equality: array![[1.0]],
            })
        };
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        };
        let options = OuterApproximationOptions {
            assume_convex,
            ..Default::default()
        };
        let result =
            outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
        assert_eq!(result.status, expected, "{}", result.message);
        let recovery = &result.local_runs[result.feasibility_runs[0]].result;
        assert_eq!(recovery.objective_value, Some((1.5 - tolerance).powi(2)));
        if tolerance > 0.0 {
            assert_eq!(result.lower_bound, Some(1.0));
            assert_eq!(result.objective_value, Some(1.0));
        } else {
            assert_eq!(result.feasible, Some(false));
            assert_eq!(result.lower_bound, None);
        }
    }
    Ok(())
}

/// The recovery objective must not overflow on a constant finite violation.
#[test]
fn large_violation_reaches_the_master() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1e155], array![]);
    let mut source =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![0.0], array![0.0])?,
        array![0.0].view(),
    );
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut source);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[0.0]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        jacobian: Some(&mut jacobian),
        ..Default::default()
    };
    let options = OuterApproximationOptions {
        assume_convex: true,
        ..Default::default()
    };
    let result = outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    let recovery = &result.local_runs[result.feasibility_runs[0]].result;
    assert_eq!(recovery.objective_value, Some(1.0));
    Ok(())
}

/// An overflowing squared excess must preserve the work of both local solves.
#[test]
fn recovery_probe_overflow_keeps_the_attempt() -> Result<()> {
    let mut cost = |_: ArrayView1<'_, f64>| Ok(0.0);
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![1.0 + 1e200 * x[1].powi(2)], array![])
    };
    let mut source =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![0.0, -1.0], array![0.0, 1.0])?,
        array![0.0, 0.0].view(),
    );
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut source);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.0, 0.0]);
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[0.0, 2e200 * x[1]]],
            equality: Array2::zeros((0, 2)),
        })
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        jacobian: Some(&mut jacobian),
        ..Default::default()
    };
    let options = OuterApproximationOptions {
        assume_convex: true,
        ..Default::default()
    };
    let result = outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.counts.subproblems, 2);
    assert_eq!(result.local_runs.len(), 2);
    assert_eq!(result.feasibility_runs, vec![1]);
    let recovery = &result.local_runs[1].result;
    assert_eq!(recovery.status, OptimizationStatus::NumericalError);
    assert!(recovery.counts.objective > 1);
    assert_eq!(recovery.initial_objective_value, Some(1.0));
    Ok(())
}

/// A denied transformed objective must preserve the original counts and callbacks.
#[test]
fn budget_denies_the_first_recovery_batch() -> Result<()> {
    let mut objective_rows = 0;
    let mut constraint_rows = 0;
    let mut cost = |x: ArrayView1<'_, f64>| {
        objective_rows += 1;
        Ok(x[0])
    };
    let mut rows = |x: ArrayView1<'_, f64>| {
        constraint_rows += 1;
        ConstraintResiduals::new(array![], array![x[0] - 1.0])
    };
    let mut source =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(0, 1, 0.0)?)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![0.0], array![3.0])?,
        array![0.0].view(),
    );
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut source);
    problem.evaluation_budget = EvaluationBudget { total: Some(4) };
    let result = outer_approximation(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.total(), 4);
    let recovery = &result.local_runs[result.feasibility_runs[0]].result;
    assert_eq!(recovery.status, OptimizationStatus::MaxEvaluations);
    let observed = problem
        .constraints
        .as_mut()
        .unwrap()
        .evaluate(array![1.0].view())?;
    assert_eq!(observed.equality, array![0.0]);
    assert_eq!(result.counts.constraints + 1, constraint_rows);
    assert_eq!(result.counts.objective, objective_rows);
    Ok(())
}

/// Rounding the tangent offset to nearest would exclude the known minimum.
#[test]
fn tangent_offsets_round_outward() -> Result<()> {
    let tiny = 2.0_f64.powi(-54);
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0] - 1.0 - tiny);
    let bounds = PointBounds::new(array![1.0], array![2.0])?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![1.0].view());
    problem.integer_variables = vec![0];
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.0]);
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        ..Default::default()
    };
    let options = OuterApproximationOptions {
        assume_convex: true,
        ..Default::default()
    };
    let result = outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert!(result.lower_bound.unwrap() <= -tiny);
    Ok(())
}

/// The exact excess exceeds the largest representable value by one.
#[test]
fn unavailable_linear_witness_cannot_qualify_the_start() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut rows = LinearConstraints {
        inequality_matrix: array![[f64::MAX, 1.0]],
        inequality_rhs: array![0.0],
        ..LinearConstraints::empty(2)
    };
    let mut source = NonlinearConstraints::from_linear(&mut rows, f64::MAX)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![1.0, 1.0], array![1.0, 1.0])?,
        array![1.0, 1.0].view(),
    );
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut source);
    let result = outer_approximation(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.feasible, None);
    assert_eq!(result.initial_objective_value, Some(1.0));
    assert_eq!(result.objective_value, None);
    Ok(())
}

/// A progress callback may stop before testing even a zero checked gap.
#[test]
fn callback_precedes_the_gap_test_without_history() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![0.0], array![2.0])?,
        array![0.0].view(),
    );
    problem.integer_variables = vec![0];
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        ..Default::default()
    };
    let mut stop = |record: &OuterApproximationIteration| record.lower_bound == Some(0.0);
    let options = OuterApproximationOptions {
        assume_convex: true,
        history_limit: Some(0),
        ..Default::default()
    };
    let result = outer_approximation_with_callbacks(
        &mut problem,
        &options,
        &mut callbacks,
        Some(&mut stop),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty());
    assert_eq!(result.absolute_gap, Some(0.0));
    Ok(())
}

/// Invalid gap tolerances and local solver choices must fail before model work.
#[test]
fn invalid_options_return_input_errors() {
    for options in [
        OuterApproximationOptions {
            absolute_gap: f64::INFINITY,
            ..Default::default()
        },
        OuterApproximationOptions {
            local_solver: Box::new(PointSolver::NelderMead(Default::default())),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            options.validate(),
            Err(designopt_core::DesignOptError::InvalidInput(_))
        ));
    }
}
