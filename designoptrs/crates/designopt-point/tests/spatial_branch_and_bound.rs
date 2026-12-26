//! Check spatial bounds, signed relaxations and the separation of local evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::mixed_integer_nonlinear;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintCallback, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, ContextConstraintJacobian, NonlinearConstraints, SqpOptions,
};
use designopt_point::intervals::Interval;
use designopt_point::spatial_branch_and_bound::{
    SpatialBranchAndBoundOptions, spatial_branch_and_bound, spatial_branch_and_bound_with_callbacks,
};
use designopt_point::workflow::{PointProblem, PointSolver, SolverDetails};
use designopt_point::{
    EvaluationBudget, Objective, ObjectiveGradient, OptimizationStatus, PointBounds,
};
use ndarray::{Array2, ArrayView1, array};
use num_rational::BigRational;

/// A fractional relaxation on the disk must not replace the best integer design.
#[test]
fn integer_disk_has_a_checked_global_gap() -> Result<()> {
    let case = mixed_integer_nonlinear()?;
    let zero = Interval::new(0., 0.)?;
    let two = Interval::new(2., 2.)?;
    for solver in [
        PointSolver::Sqp(Default::default()),
        PointSolver::InteriorPoint(Default::default()),
    ] {
        let options = SpatialBranchAndBoundOptions {
            local_solver: Box::new(solver),
            ..Default::default()
        };
        let mut cost = |x: ArrayView1<'_, f64>| case.problem.objective(x);
        let mut rows = |x: ArrayView1<'_, f64>| case.problem.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut problem = PointProblem::new(
            &mut cost,
            case.problem.bounds.clone(),
            case.problem.initial_design.view(),
        );
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = case.problem.integer_variables.clone();
        let result = spatial_branch_and_bound_with_callbacks(
            &mut problem,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-1., -1.])),
                jacobian: Some(&mut |x: ArrayView1<'_, f64>| {
                    Ok(ConstraintJacobians {
                        inequality: array![[2. * x[0], 2. * x[1]]],
                        equality: Array2::zeros((0, 2)),
                    })
                }),
                ..Default::default()
            },
            Some(&mut |_| {
                Ok(vec![
                    array![[zero, zero], [zero, zero]],
                    array![[two, zero], [zero, two]],
                ])
            }),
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
        assert!(result.bound_rigorous && result.success);
        assert_eq!(result.point[0], case.design[0]);
        assert!((result.point[1] - case.design[1]).abs() < 1e-6);
        assert!(result.lower_bound.unwrap() <= case.value);
        assert!((0.0..=options.absolute_gap).contains(&result.absolute_gap.unwrap()));
        assert!(
            result
                .local_runs
                .iter()
                .all(|run| run.result.point[0].fract() == 0.0)
        );
    }
    Ok(())
}

/// The original residuals must reach a Jacobian provider even on a shifted solve.
#[test]
fn signed_relaxation_keeps_original_derivative_contexts() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![0.125 - x[0].powi(2)], array![x[0].powi(2) - 0.25])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 1, 0.)?)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1.], array![1.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut constraints);
    let mut gradient =
        ObjectiveGradient::new(|objective: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            assert_eq!(objective.evaluate(x)?, -x[0].powi(2));
            Ok(-2. * &x)
        });
    let mut jacobian = ContextConstraintJacobian::new(
        |source: &mut dyn ConstraintCallback, x: ArrayView1<'_, f64>| {
            let values = source.evaluate(x)?;
            assert_eq!(values.inequality, array![0.125 - x[0].powi(2)]);
            assert_eq!(values.equality, array![x[0].powi(2) - 0.25]);
            Ok(ConstraintJacobians {
                inequality: array![[-2. * x[0]]],
                equality: array![[2. * x[0]]],
            })
        },
    );
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &SpatialBranchAndBoundOptions {
            max_iterations: 1,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        Some(&mut |_| {
            Ok(vec![
                array![[Interval::new(-2., -2.)?]],
                array![[Interval::new(-2., -2.)?]],
                array![[Interval::new(2., 2.)?]],
            ])
        }),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!(result.history[0].alpha, array![1., 1., 0., 1.]);
    let relaxed = &result.relaxation_runs[0].result;
    assert_eq!(
        relaxed.final_constraints.as_ref().unwrap().inequality,
        array![-0.875, -0.25, -0.75]
    );
    assert_eq!(result.feasible, Some(false));
    assert_eq!(result.lower_bound, Some(-1.));
    Ok(())
}

/// Only the negative equality row loses curvature when its shift cancels the quadratic.
#[test]
fn signed_multiplier_seeds_weight_the_correct_rows() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(2. * x[0].powi(2));
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0].powi(2) - 0.125], array![x[0] + x[0].powi(2)])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1.], array![1.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut constraints);
    for (inequality, equality, relaxed, original) in [
        (None, Some(array![0.]), 4., 4.),
        (Some(array![3.]), None, 10., 10.),
        (Some(array![3.]), Some(array![1.]), 12., 12.),
        (Some(array![3.]), Some(array![-1.]), 10., 8.),
    ] {
        let local = SqpOptions {
            initial_inequality_multipliers: inequality,
            initial_equality_multipliers: equality,
            ..Default::default()
        };
        let result = spatial_branch_and_bound_with_callbacks(
            &mut problem,
            &SpatialBranchAndBoundOptions {
                local_solver: Box::new(PointSolver::Sqp(local)),
                max_iterations: 1,
                ..Default::default()
            },
            &mut ConstrainedCallbacks::default(),
            Some(&mut |_| {
                Ok(vec![
                    array![[Interval::new(4., 4.)?]],
                    array![[Interval::new(2., 2.)?]],
                    array![[Interval::new(2., 2.)?]],
                ])
            }),
            None,
        )?;
        for (run, expected) in [
            (&result.relaxation_runs[0], relaxed),
            (&result.local_runs[0], original),
        ] {
            let SolverDetails::Constrained(details) = &run.result.details else {
                panic!("Missing local solve diagnostics");
            };
            let step = details.history[0].sqp.as_ref().unwrap();
            let curvature = step.curvature_matrix.as_ref().unwrap()[(0, 0)];
            assert!((curvature - expected).abs() < 1e-6);
        }
    }
    Ok(())
}

/// The negative sign of x squared minus two is necessary to exclude the whole box.
#[test]
fn negative_equality_plane_can_prove_infeasibility() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0].powi(2) - 2.]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1.], array![1.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut constraints);
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &Default::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(2. * &x)),
            jacobian: Some(&mut |x: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: Array2::zeros((0, 1)),
                    equality: array![[2. * x[0]]],
                })
            }),
            ..Default::default()
        },
        Some(&mut |_| Ok(vec![array![[Interval::new(2., 2.)?]]; 2])),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(result.bound_rigorous && result.history[0].excluded);
    assert_eq!(result.lower_bound, None);
    Ok(())
}

/// A single unverified child must invalidate certification through later boxes.
#[test]
fn missing_enclosure_prevents_pruning_and_success() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1.], array![1.])?,
        array![0.].view(),
    );
    let options = SpatialBranchAndBoundOptions {
        max_iterations: 3,
        ..Default::default()
    };
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(-2. * &x)),
            ..Default::default()
        },
        Some(&mut |coords| {
            Ok(vec![array![[Interval::with_rigor(
                -2.,
                -2.,
                coords[0].upper() != 0.
            )?]]])
        }),
        None,
    )?;
    assert_eq!(result.history[0].lower_bound, Some(-1.));
    for search in [
        result,
        spatial_branch_and_bound(&mut problem, &options, None)?,
    ] {
        assert!(!search.bound_rigorous && !search.success);
        assert_eq!(search.status, OptimizationStatus::MaxIterations);
        assert_eq!(search.lower_bound, None);
        assert_eq!(search.absolute_gap, None);
    }
    Ok(())
}

/// Cover endpoint roundoff and directions too narrow for local derivative probes.
#[test]
fn rounded_slopes_keep_exact_endpoint_minima_below_the_incumbent() -> Result<()> {
    for (left, right) in [(-0.2, 1.1), (1., 1.0_f64.next_up())] {
        let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::new(array![left], array![right])?,
            array![left.max(0.)].view(),
        );
        let mut local = SqpOptions::default();
        local.common.max_iterations = 0;
        let result = spatial_branch_and_bound_with_callbacks(
            &mut problem,
            &SpatialBranchAndBoundOptions {
                max_iterations: 1,
                absolute_gap: 0.,
                relative_gap: 0.,
                local_solver: Box::new(PointSolver::Sqp(local)),
                ..Default::default()
            },
            &mut ConstrainedCallbacks {
                gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(-2. * &x)),
                ..Default::default()
            },
            Some(&mut |_| Ok(vec![array![[Interval::new(-2., -2.)?]]])),
            None,
        )?;
        let endpoint = BigRational::from_float(right).unwrap();
        let lower = BigRational::from_float(result.lower_bound.unwrap()).unwrap();
        assert!(lower <= -(&endpoint * &endpoint));
        assert!(result.bound_rigorous && !result.success && result.absolute_gap.unwrap() > 0.);
    }
    Ok(())
}

/// A finite Hessian enclosure can require a quadratic correction too large to represent.
#[test]
fn overflowing_correction_prevents_certification() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-2.], array![2.])?,
        array![0.].view(),
    );
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &SpatialBranchAndBoundOptions {
            max_iterations: 1,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(2. * &x)),
            ..Default::default()
        },
        Some(&mut |_| Ok(vec![array![[Interval::new(-1e308, 1e308)?]]])),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.bound_rigorous && result.lower_bound.is_none());
    Ok(())
}

/// A zero shift must not multiply a displacement outside the finite range by zero.
#[test]
fn zero_shifts_do_not_require_a_representable_box_width() -> Result<()> {
    let mut cost = |_: ArrayView1<'_, f64>| Ok(0.);
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1e308], array![1e308])?,
        array![1e308].view(),
    );
    problem.constraints = Some(&mut constraints);
    let mut local = SqpOptions::default();
    local.common.max_iterations = 1;
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &SpatialBranchAndBoundOptions {
            max_iterations: 1,
            local_solver: Box::new(PointSolver::Sqp(local)),
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![0.])),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: array![[0.]],
                    equality: Array2::zeros((0, 1)),
                })
            }),
            ..Default::default()
        },
        Some(&mut |_| Ok(vec![array![[Interval::new(0., 0.)?]]; 2])),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Optimal);
    assert!(result.bound_rigorous && result.absolute_gap == Some(0.));
    Ok(())
}

/// A denied estimate batch leaves the original incumbent and charges only invoked rows.
#[test]
fn interrupted_stencil_keeps_counted_incumbent() -> Result<()> {
    let mut calls = 0;
    let mut cost = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(x[0].powi(2))
    };
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::new(array![-1.], array![1.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut constraints);
    problem.evaluation_budget = EvaluationBudget { total: Some(5) };
    let result = spatial_branch_and_bound(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.counts.objective, calls);
    assert_eq!(result.counts.total(), 5);
    assert!(!result.bound_rigorous);
    Ok(())
}

/// A missing Hessian or an unbounded interval cannot define a checked relaxation.
#[test]
fn invalid_options_boxes_and_missing_hessians_are_rejected() -> Result<()> {
    assert!(
        SpatialBranchAndBoundOptions {
            absolute_gap: -1.,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![0.].view());
    assert!(spatial_branch_and_bound(&mut problem, &Default::default(), None).is_err());
    problem.bounds = PointBounds::new(array![0.], array![1.])?;
    assert!(
        spatial_branch_and_bound_with_callbacks(
            &mut problem,
            &Default::default(),
            &mut ConstrainedCallbacks::default(),
            Some(&mut |_| Ok(vec![])),
            None,
        )
        .is_err()
    );
    Ok(())
}
