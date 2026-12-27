//! Check nonlinear tree bounds, incumbent evidence and interruptions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, NonlinearConstraints,
    SqpOptions,
};
use designopt_point::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundOptions, nonlinear_branch_and_bound,
    nonlinear_branch_and_bound_with_callbacks,
};
use designopt_point::programming::LinearConstraints;
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};

/// A fractional optimum on the disk must not replace the winning integer slice.
#[test]
fn disk_bounds_cover_every_assignment() -> Result<()> {
    for local_solver in [
        PointSolver::Sqp(Default::default()),
        PointSolver::InteriorPoint(Default::default()),
    ] {
        let options = NonlinearBranchAndBoundOptions {
            assume_convex: true,
            local_solver: Box::new(local_solver),
            ..Default::default()
        };
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x.sum());
        let mut row =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x.dot(&x) - 4.0], array![]);
        let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut row, None, None)?;
        let bounds = PointBounds::new(array![0., 0.], array![2., 2.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0., 0.].view());
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1., -1.]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[2. * x[0], 2. * x[1]]],
                equality: Array2::zeros((0, 2)),
            })
        };
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        };
        let result = nonlinear_branch_and_bound_with_callbacks(
            &mut problem,
            &options,
            &mut callbacks,
            None,
        )?;
        assert_eq!(
            result.status,
            OptimizationStatus::Optimal,
            "{} {:?} {:?}",
            result.message,
            result.point,
            result.lower_bound
        );
        assert!(result.success);
        assert_eq!(result.point[0], 1.0);
        assert!((result.point[1] - 3f64.sqrt()).abs() < 1e-6);
        assert!(result.lower_bound.unwrap() <= -1.0 - 3f64.sqrt());
        assert!((0.0..=options.absolute_gap).contains(&result.absolute_gap.unwrap()));
        assert!(result.heuristic_gap.unwrap() > 0.09);
        assert_eq!(result.local_runs.len(), result.n_iterations);
    }
    Ok(())
}

/// Unchecked integral endpoints must leave better siblings available.
#[test]
fn numerical_derivatives_never_prune_integer_assignments() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![3.])?,
        array![0.].view(),
    );
    problem.integer_variables = vec![0];
    let mut sqp = SqpOptions::default();
    sqp.common.max_iterations = 0;
    let options = NonlinearBranchAndBoundOptions {
        assume_convex: true,
        local_solver: Box::new(PointSolver::Sqp(sqp)),
        ..Default::default()
    };
    let result = nonlinear_branch_and_bound(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert_eq!(result.objective_value, Some(-3.0));
    assert_eq!(result.lower_bound, None);
    assert_eq!(result.absolute_gap, None);
    assert!(result.stationarity_evidence.unwrap().stationary);
    Ok(())
}

/// The two signs of an equality must include the original row tolerance.
#[test]
fn equality_can_exclude_or_admit_integer_assignments() -> Result<()> {
    for (tolerance, expected) in [
        (0.0, OptimizationStatus::Infeasible),
        (0.5, OptimizationStatus::Optimal),
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
        let mut rows = LinearConstraints {
            equality_matrix: array![[1.]],
            equality_rhs: array![1.5],
            ..LinearConstraints::empty(1)
        };
        let mut constraints = NonlinearConstraints::from_linear(&mut rows, tolerance)?;
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::new(array![0.], array![3.])?,
            array![0.].view(),
        );
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.]);
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let options = NonlinearBranchAndBoundOptions {
            assume_convex: true,
            ..Default::default()
        };
        let result = nonlinear_branch_and_bound_with_callbacks(
            &mut problem,
            &options,
            &mut callbacks,
            None,
        )?;
        assert_eq!(
            result.status, expected,
            "{} {:?} {:?}",
            result.message, result.point, result.lower_bound
        );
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

/// A small descent rate can still leave a large gap over a wide interval.
#[test]
fn local_stationarity_does_not_close_a_global_gap() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-1e-8 * x[1]);
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![0., 0.], array![0., 1e8])?,
        array![0., 0.].view(),
    );
    problem.integer_variables = vec![0];
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0., -1e-8]);
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        ..Default::default()
    };
    let options = NonlinearBranchAndBoundOptions {
        assume_convex: true,
        ..Default::default()
    };
    let result =
        nonlinear_branch_and_bound_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(result.lower_bound.unwrap() <= -1.0);
    assert!(result.absolute_gap.unwrap() > 0.9);
    assert!(!result.success);
    Ok(())
}

/// A rounded finite residual cannot qualify an exact violation outside the finite range.
#[test]
fn linear_overflow_leaves_feasibility_unknown() -> Result<()> {
    let increment = 2f64.powi(969);
    for n in [1, 2] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
        let mut rows = LinearConstraints {
            inequality_matrix: Array2::from_shape_fn((1, n), |(_, j)| {
                if j == 0 { f64::MAX } else { increment }
            }),
            inequality_rhs: array![-increment],
            ..LinearConstraints::empty(n)
        };
        let mut constraints = NonlinearConstraints::from_linear(&mut rows, f64::MAX)?;
        let start = Array1::ones(n);
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::new(start.clone(), start.clone())?,
            start.view(),
        );
        problem.integer_variables = vec![0];
        problem.constraints = Some(&mut constraints);
        let result = nonlinear_branch_and_bound(&mut problem, &Default::default(), None)?;
        assert_eq!(result.status, OptimizationStatus::NumericalError);
        assert_eq!(result.feasible, None);
        assert_eq!(result.initial_objective_value, Some(1.0));
        assert_eq!(result.objective_value, None);
        assert!(result.local_runs.is_empty());
    }
    Ok(())
}

/// The last affordable objective row cannot displace an earlier complete observation.
#[test]
fn interrupted_relaxation_retains_the_incumbent_and_charges_rows() -> Result<()> {
    let mut objective_rows = 0;
    let mut constraint_rows = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_rows += 1;
        Ok((x[0] - 2.).powi(2))
    };
    let mut row = |x: ArrayView1<'_, f64>| {
        constraint_rows += 1;
        ConstraintResiduals::new(array![x[0] - 2.], array![])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut row, None, None)?;
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![3.])?,
        array![0.].view(),
    );
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut constraints);
    problem.evaluation_budget = EvaluationBudget { total: Some(3) };
    let result = nonlinear_branch_and_bound(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(
        result.local_runs.last().unwrap().result.status,
        OptimizationStatus::MaxEvaluations
    );
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.objective_value, Some(4.0));
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.counts.objective, objective_rows);
    assert_eq!(result.counts.constraints, constraint_rows);
    assert_eq!(result.counts.total(), 3);
    Ok(())
}
