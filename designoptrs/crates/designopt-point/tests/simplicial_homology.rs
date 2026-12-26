// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Check graph minima, local solver evidence and shared row limits.

use std::f64::consts::PI;

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::branin;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::nelder_mead::NelderMeadOptions;
use designopt_point::population::ConstraintSelection;
use designopt_point::simplicial_homology_global_optimization::{
    SimplicialHomologyIteration, SimplicialHomologyOptions, simplicial_homology_global_optimization,
};
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{
    EvaluationBudget, EvaluationOptions, Objective, OptimizationStatus, PointBounds,
    RowBatchObjective,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vector {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    sign: f64,
    max_evaluations: usize,
    status: String,
    history: Vec<Grid>,
}

#[derive(Deserialize)]
struct Grid {
    vertex_count: usize,
    pool_size: usize,
    starts: Vec<[f64; 3]>,
}

/// Only the lower-to-upper diagonal connects the opposite free corners.
#[test]
fn simplicial_homology_matches_designoptpy() -> Result<()> {
    let vector: Vector = serde_json::from_str(include_str!(
        "data/reference-vectors/G130-simplicial-homology.json"
    ))
    .unwrap();
    for case in vector.cases {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok(case.sign * (x[0] - x[2]).powi(2) + 0.1 * x[0]);
        let bounds = PointBounds::new(array![0., 7., 0.], array![1., 7., 1.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0., 7., 0.].view());
        let options = SimplicialHomologyOptions {
            initial_subdivisions: 1,
            max_iterations: 1,
            max_evaluations: case.max_evaluations,
            local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
                max_iterations: 0,
                ..Default::default()
            })),
            ..Default::default()
        };
        let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status.as_str(), case.status);
        assert_eq!(result.history.len(), case.history.len());
        for (record, expected) in result.history.iter().zip(case.history) {
            assert_eq!(record.vertex_count, expected.vertex_count);
            assert_eq!(record.pool_size, expected.pool_size);
            assert_eq!(record.starts, Array2::from(expected.starts));
        }
        assert!(result.candidates().all(|run| !run.result.success));
    }
    Ok(())
}

/// Grid refinement reuses observations and keeps convergence evidence local to each Branin solve.
#[test]
fn branin_grid_reuse_and_local_evidence() -> Result<()> {
    let mut rows = 0;
    let mut objective = RowBatchObjective::new(|x: ArrayView2<'_, f64>| {
        rows += x.nrows();
        for row in x.rows() {
            assert!((-5.0..=10.0).contains(&row[0]) && (0.0..=15.0).contains(&row[1]));
        }
        branin(x)
    });
    let bounds = PointBounds::new(array![-5., 0.], array![10., 15.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 0.].view());
    let options = SimplicialHomologyOptions {
        candidate_tolerance: 1e-4,
        ..Default::default()
    };
    let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::PoolSizeStable);
    assert!(!result.budget_exhausted);
    assert!(!result.success);
    assert!((result.objective_value.unwrap() - 5.0 / (4.0 * PI)).abs() < 1e-10);
    assert!(
        result
            .candidates()
            .all(|run| run.result.status == OptimizationStatus::Converged)
    );
    let mut locations: Vec<_> = result.candidates().map(|run| run.result.point[0]).collect();
    locations.sort_by(f64::total_cmp);
    assert_eq!(locations.len(), 3);
    for (x, expected) in locations.iter().zip([-PI, PI, 3.0 * PI]) {
        assert!((x - expected).abs() < 1e-5);
    }
    let last = result.history.last().unwrap();
    assert_eq!(Some(last.stable_iterations), options.stable_iterations);
    assert_eq!(rows, result.counts.objective);
    let local_rows: usize = result
        .local_runs
        .iter()
        .map(|run| 1 + run.counts.objective)
        .sum();
    assert_eq!(rows, last.vertex_count + local_rows);
    assert_eq!(result.counts.subproblems, result.local_runs.len());
    assert_eq!(last.counts, result.counts);
    Ok(())
}

/// The plateau fallback leaves the strict pool empty and a progress stop precedes stability.
#[test]
fn plateau_progress_and_thinning() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| Ok(0.0);
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    let options = SimplicialHomologyOptions {
        stable_iterations: Some(1),
        history_limit: Some(1),
        retain_evaluations: true,
        ..Default::default()
    };
    let mut stop = |record: &SimplicialHomologyIteration| record.iteration == 2;
    let result = simplicial_homology_global_optimization(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.local_runs.len(), 2);
    assert_eq!(result.candidate_indices, [0]);
    assert_eq!(result.history.len(), 1);
    let record = &result.history[0];
    assert_eq!(record.pool_size, 0);
    assert_eq!(record.stable_iterations, 1);
    assert_eq!(record.starts, array![[-1.]]);
    assert!(record.evaluation.is_some());
    Ok(())
}

/// An interrupted grid or local solve preserves the accepted residual within both row caps.
#[test]
fn outer_cap_preserves_constraint_witness() -> Result<()> {
    for cap in [0, 5, 12, 19] {
        let mut objectives = 0;
        let mut constraints = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            objectives += 1;
            Ok(-x[0])
        };
        let mut residual = |x: ArrayView1<'_, f64>| {
            constraints += 1;
            ConstraintResiduals::new(array![x[0] + 1.0], array![])
        };
        let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
        let bounds = PointBounds::new(array![-1.], array![1.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
        problem.constraints = Some(&mut source);
        problem.evaluation_budget = EvaluationBudget { total: Some(cap) };
        let options = SimplicialHomologyOptions {
            max_evaluations: 17,
            ..Default::default()
        };
        let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && result.budget_exhausted);
        assert_eq!(objectives, result.counts.objective);
        assert_eq!(constraints, result.counts.constraints);
        assert!(objectives + constraints <= cap.min(options.max_evaluations));
        if cap == 0 {
            assert_eq!(result.point, array![0.]);
            assert_eq!(result.feasible, None);
            assert_eq!(result.objective_value, None);
        } else {
            assert_eq!(result.point, array![-1.]);
            assert_eq!(result.feasible, Some(true));
            assert_eq!(result.final_constraints.unwrap().inequality[0], 0.0);
        }
        if cap >= 12 {
            assert_eq!(
                result.local_runs[0].result.status,
                OptimizationStatus::MaxEvaluations
            );
        }
    }
    Ok(())
}

/// A separate local cap can deny the first observation without stopping the outer search.
#[test]
fn independent_local_cap() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.constraints = Some(&mut source);
    let options = SimplicialHomologyOptions {
        max_iterations: 2,
        local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
            max_evaluations: Some(1),
            ..Default::default()
        })),
        ..Default::default()
    };
    let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(result.budget_exhausted);
    assert_eq!(result.local_runs.len(), 2);
    assert_eq!(result.candidates().len(), 0);
    assert_eq!((result.counts.objective, result.counts.constraints), (5, 5));
    Ok(())
}

/// An endpoint with a better raw objective can lose under the outer penalty.
#[test]
fn separate_merit_policies() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let bounds = PointBounds::new(array![-2.], array![2.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.constraints = Some(&mut source);
    let options = SimplicialHomologyOptions {
        max_iterations: 1,
        constraint_selection: ConstraintSelection::ScalarMerit,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![10.0],
            ..Default::default()
        },
        ..Default::default()
    };
    let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
    let local = &result.candidates().next().unwrap().result;
    assert!(local.objective_value.unwrap() < 1e-10);
    assert_eq!(result.point, array![0.]);
    assert_eq!(result.objective_value, Some(1.0));
    Ok(())
}

/// A fixed box uses one observation and reports a budget stop only at the row limit.
#[test]
fn fixed_box() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let bounds = PointBounds::new(array![2.], array![2.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![2.].view());
    for (max_evaluations, status) in [
        (1, OptimizationStatus::MaxEvaluations),
        (2, OptimizationStatus::EvaluationsCompleted),
    ] {
        let options = SimplicialHomologyOptions {
            max_evaluations,
            ..Default::default()
        };
        let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status, status);
        assert_eq!(result.counts.objective, 1);
        assert_eq!(result.n_iterations, 0);
        assert!(result.local_runs.is_empty());
    }
    Ok(())
}

/// Rounding away a midpoint must not produce a false pool stability signal.
#[test]
fn coincident_grid_coordinates() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let bounds = PointBounds::new(array![1.], array![1.0_f64.next_up()])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.].view());
    let options = SimplicialHomologyOptions {
        initial_subdivisions: 1,
        stable_iterations: Some(1),
        local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
            max_iterations: 0,
            ..Default::default()
        })),
        ..Default::default()
    };
    let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.objective_value, Some(1.0));
    Ok(())
}

/// Rejected vertices cannot supply a fallback start.
#[test]
fn unavailable_vertices() -> Result<()> {
    struct Rejected;
    impl Objective for Rejected {
        fn evaluate(&mut self, _: ArrayView1<'_, f64>) -> Result<f64> {
            Ok(f64::INFINITY)
        }
        fn allows_positive_infinity(&self) -> bool {
            true
        }
    }
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut objective = Rejected;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    let result = simplicial_homology_global_optimization(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NoFiniteCandidate);
    assert!(result.local_runs.is_empty());
    Ok(())
}

/// A tiny row budget still admits a prefix of a grid too large to index.
#[test]
fn large_grid_prefix() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x.sum());
    let bounds = PointBounds::new(Array1::zeros(80), Array1::ones(80))?;
    let mut problem = PointProblem::new(&mut objective, bounds, Array1::zeros(80).view());
    problem.initial_design = Array2::zeros((0, 80));
    let options = SimplicialHomologyOptions {
        max_evaluations: 2,
        ..Default::default()
    };
    let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.objective_value, Some(0.0));
    assert!(result.local_runs.is_empty());
    Ok(())
}

/// A huge grid can fit a small row budget. An unaddressable prefix must fail before evaluation.
#[test]
fn rejects_unaddressable_grid_prefix() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected evaluation") };
    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 0.].view());
    let options = SimplicialHomologyOptions {
        initial_subdivisions: 1 << (usize::BITS / 2),
        max_iterations: 1,
        max_evaluations: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        simplicial_homology_global_optimization(&mut problem, &options, None),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}

/// Invalid controls must fail before any callback can run.
#[test]
fn invalid_controls() {
    for options in [
        SimplicialHomologyOptions {
            initial_subdivisions: usize::MAX,
            ..Default::default()
        },
        SimplicialHomologyOptions {
            initial_subdivisions: 0,
            ..Default::default()
        },
        SimplicialHomologyOptions {
            stable_iterations: Some(0),
            ..Default::default()
        },
        SimplicialHomologyOptions {
            candidate_tolerance: f64::INFINITY,
            ..Default::default()
        },
        SimplicialHomologyOptions {
            local_solver: Box::new(PointSolver::Multistart(Default::default())),
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
    }
}
