// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multistart selection, shared row limits and local evidence.

use designopt_core::Result;
use designopt_point::benchmarks::branin;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::multistart::{
    MultistartIteration, MultistartOptions, StartSelection, multistart,
};
use designopt_point::nelder_mead::NelderMeadOptions;
use designopt_point::population::ConstraintSelection;
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{
    EvaluationBudget, EvaluationOptions, OptimizationStatus, PointBounds, RowBatchObjective,
};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vector {
    initial_design: Vec<[f64; 1]>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    max_iterations: usize,
    batch_size: usize,
    sigma: f64,
    local_options: LocalOptions,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct LocalOptions {
    max_iterations: usize,
    initial_step: f64,
}

#[derive(Deserialize)]
struct Case {
    start_selection: StartSelection,
    max_evaluations: usize,
    point: Vec<f64>,
    objective_value: serde_json::Value,
    status: String,
    success: bool,
    n_iterations: usize,
    counts: Counts,
    starts: Vec<Vec<f64>>,
    candidate_indices: Vec<usize>,
    critical_distance: Option<f64>,
}

#[derive(Deserialize)]
struct Counts {
    objective: usize,
    objective_batches: usize,
    subproblems: usize,
}

/// Equal-valued samples cannot block one another. Only the candidate list merges duplicates.
#[test]
fn supplied_samples_match_designoptpy() -> Result<()> {
    let v: Vector =
        serde_json::from_str(include_str!("data/reference-vectors/G101-multistart.json")).unwrap();
    let mut objective =
        RowBatchObjective::new(|x: ArrayView2<'_, f64>| Ok(x.column(0).mapv(|t| t * t)));
    let bounds = PointBounds::new(v.lower.into(), v.upper.into())?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.initial_design = Array2::from(v.initial_design);
    for case in v.cases {
        let options = MultistartOptions {
            start_selection: case.start_selection,
            batch_size: v.batch_size,
            max_iterations: v.max_iterations,
            max_evaluations: case.max_evaluations,
            sigma: v.sigma,
            local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
                max_iterations: v.local_options.max_iterations,
                initial_step: v.local_options.initial_step,
                ..Default::default()
            })),
            ..Default::default()
        };
        let result = multistart(&mut problem, &options, None)?;
        assert_eq!(result.point.to_vec(), case.point);
        assert_eq!(result.objective_value, case.objective_value.as_f64());
        assert_eq!(result.status.as_str(), case.status);
        assert_eq!(result.success, case.success);
        assert_eq!(result.n_iterations, case.n_iterations);
        assert_eq!(result.counts.objective, case.counts.objective);
        assert_eq!(
            result.counts.objective_batches,
            case.counts.objective_batches
        );
        assert_eq!(result.counts.subproblems, case.counts.subproblems);
        assert_eq!(result.candidate_indices, case.candidate_indices);
        let starts: Vec<_> = result
            .local_runs
            .iter()
            .map(|run| run.start.to_vec())
            .collect();
        assert_eq!(starts, case.starts);
        if let Some(radius) = case.critical_distance {
            assert!((result.history[0].critical_distance.unwrap() - radius).abs() < 1e-14);
        }
    }
    Ok(())
}

/// The published Branin minimum does not turn a local convergence test into a global claim.
#[test]
fn branin_preserves_local_evidence() -> Result<()> {
    let bounds = PointBounds::new(array![-5., 0.], array![10., 15.])?;
    let mut objective = RowBatchObjective::new(branin);
    let mut problem = PointProblem::new(&mut objective, bounds, array![3., 2.].view());
    for start_selection in StartSelection::ALL {
        let options = MultistartOptions {
            start_selection,
            batch_size: 4,
            max_iterations: 2,
            seed: 42,
            ..Default::default()
        };
        let result = multistart(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxIterations);
        assert!(!result.success);
        assert!(
            (result.objective_value.unwrap() - 5.0 / (4.0 * std::f64::consts::PI)).abs() < 1e-10
        );
        assert!(result.candidates().any(|run| run.result.success));
        assert!(
            result
                .local_runs
                .iter()
                .all(|run| problem.bounds.contains(run.start.view()))
        );
    }
    Ok(())
}

/// A short shared budget preserves the earlier feasible residual, even at repeated coordinates.
#[test]
fn shared_cap_preserves_actual_witness() -> Result<()> {
    for cap in [0, 3, 7, 12] {
        let mut rows = 0;
        let mut constraints = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            rows += 1;
            Ok(x[0].powi(2))
        };
        let mut residual = |_: ArrayView1<'_, f64>| {
            constraints += 1;
            ConstraintResiduals::new(array![if constraints == 1 { -1.0 } else { 1.0 }], array![])
        };
        let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::new(array![-2.], array![2.])?,
            array![1.].view(),
        );
        problem.constraints = Some(&mut source);
        problem.evaluation_budget = EvaluationBudget { total: Some(cap) };
        let result = multistart(
            &mut problem,
            &MultistartOptions {
                batch_size: 1,
                retain_evaluations: true,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(result.counts.objective, rows);
        assert_eq!(result.counts.constraints, constraints);
        assert!(rows + constraints <= cap);
        if cap == 0 {
            assert_eq!(result.feasible, None);
            assert!(result.local_runs.is_empty());
        } else {
            assert_eq!(result.feasible, Some(true));
            assert_eq!(result.final_constraints.unwrap().inequality[0], -1.0);
        }
        if cap >= 7 {
            assert_eq!(
                result.local_runs[0].result.status,
                OptimizationStatus::MaxEvaluations
            );
        }
    }
    Ok(())
}

/// Local-only denials leave all outer work available and progress remains independent of thinning.
#[test]
fn local_cap_preserves_outer_progress() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![-2.], array![2.])?,
        array![1.].view(),
    );
    problem.constraints = Some(&mut source);
    let options = MultistartOptions {
        batch_size: 1,
        history_limit: Some(1),
        local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
            max_evaluations: Some(1),
            ..Default::default()
        })),
        ..Default::default()
    };
    let mut progress = |record: &MultistartIteration| record.iteration == 2;
    let result = multistart(&mut problem, &options, Some(&mut progress))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.local_runs.len(), 2);
    assert_eq!(result.candidates().len(), 0);
    assert_eq!((result.counts.objective, result.counts.constraints), (2, 2));
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].iteration, 2);
    Ok(())
}

/// A sample blocked by the first radius can become eligible even without a new better sample.
#[test]
fn shrinking_radius_releases_a_start() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(if x[0] == 0.0 { 0.0 } else { 1.0 });
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![8.])?,
        array![0.].view(),
    );
    problem.initial_design = array![[0.], [2.], [4.], [8.]];
    let options = MultistartOptions {
        start_selection: StartSelection::Mlsl,
        batch_size: 4,
        max_iterations: 2,
        sigma: 1.5,
        local_solver: Box::new(PointSolver::NelderMead(NelderMeadOptions {
            max_iterations: 0,
            ..Default::default()
        })),
        ..Default::default()
    };
    let result = multistart(&mut problem, &options, None)?;
    let first = &result.history[0];
    let second = &result.history[1];
    assert!(first.critical_distance.unwrap() > 2.0 && second.critical_distance.unwrap() < 2.0);
    assert!(!first.starts.iter().any(|&x| x == 2.0));
    assert!(second.starts.iter().any(|&x| x == 2.0));
    Ok(())
}

/// A local solver that ignores the constraint cannot displace a better penalized observation.
#[test]
fn outer_merit_rescores_the_local_endpoint() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![-2.], array![2.])?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut source);
    let options = MultistartOptions {
        batch_size: 1,
        max_iterations: 1,
        retain_evaluations: true,
        constraint_selection: ConstraintSelection::ScalarMerit,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![10.0],
            ..Default::default()
        },
        ..Default::default()
    };
    let result = multistart(&mut problem, &options, None)?;
    assert!(result.local_runs[0].result.objective_value.unwrap() < 1e-10);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.objective_value, Some(1.0));
    assert_eq!(
        result.history[0].evaluation.as_ref().unwrap().objective,
        1.0
    );
    Ok(())
}

/// The posterior counts only the five independent draws and excludes the supplied start.
#[test]
fn one_basin_uniform_posterior() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![-2.], array![2.])?,
        array![1.].view(),
    );
    let mut options = MultistartOptions {
        batch_size: 3,
        max_iterations: 2,
        estimate_unseen: true,
        seed: 3,
        local_solver: Box::new(PointSolver::LimitedMemoryBfgs(Default::default())),
        ..Default::default()
    };
    let result = multistart(&mut problem, &options, None)?;
    assert_eq!(result.estimated_unseen_minima, Some(1.0));
    assert_eq!(result.candidates().len(), 1);
    assert_eq!(result.local_runs.len(), 6);
    assert_eq!(
        result.counts.gradient,
        result
            .local_runs
            .iter()
            .map(|run| run.counts.gradient)
            .sum::<usize>()
    );
    options.max_iterations = 1;
    assert_eq!(
        multistart(&mut problem, &options, None)?.estimated_unseen_minima,
        None
    );
    Ok(())
}

/// Rejections relax the merit threshold. The distance test then decides which improvements launch.
#[test]
fn scatter_filters_update_independently() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![-2.], array![2.])?,
        array![1.].view(),
    );
    problem.initial_design = array![[1.], [2.]];
    let mut options = MultistartOptions {
        start_selection: StartSelection::ScatterSearch,
        batch_size: 2,
        max_iterations: 8,
        seed: 3,
        wait_cycle: 1,
        distance_factor: 3.0,
        ..Default::default()
    };
    let wide = multistart(&mut problem, &options, None)?;
    options.distance_factor = 0.01;
    let narrow = multistart(&mut problem, &options, None)?;
    assert_eq!(wide.local_runs.len(), 1);
    assert!(narrow.local_runs.len() > 1);
    let mut threshold = 1.0;
    for (a, b) in wide.history.iter().zip(&narrow.history).skip(1) {
        assert_eq!(a.samples, b.samples);
        for &merit in &a.sample_objectives {
            threshold = if merit > threshold {
                threshold + options.threshold_factor * (1.0 + threshold)
            } else {
                merit
            };
        }
        assert_eq!(a.merit_threshold, Some(threshold));
    }
    Ok(())
}

/// A box diagonal above f64::MAX must not inflate the scatter radius and suppress eligible starts.
#[test]
fn scatter_survives_overflowing_diagonal() -> Result<()> {
    let mut launched = Vec::new();
    for scale in [1.0, 1e308] {
        let edge = 0.8 * scale;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x.iter().map(|t| t / scale).sum::<f64>());
        let bounds = PointBounds::new(array![-edge, -edge], array![edge, edge])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![-edge, -edge].view());
        problem.initial_design = array![[-edge, -edge], [-edge, -edge]];
        let options = MultistartOptions {
            start_selection: StartSelection::ScatterSearch,
            batch_size: 2,
            max_iterations: 6,
            seed: 29,
            ..Default::default()
        };
        let result = multistart(&mut problem, &options, None)?;
        assert!(result.local_runs.len() > 1);
        launched.push(
            result
                .history
                .iter()
                .map(|batch| batch.starts.nrows())
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(launched[0], launched[1]);
    Ok(())
}

/// Reject invalid screening controls, biased estimates and nonlocal solvers before sampling.
#[test]
fn invalid_options() {
    for options in [
        MultistartOptions {
            sigma: f64::INFINITY,
            ..Default::default()
        },
        MultistartOptions {
            estimate_unseen: true,
            start_selection: StartSelection::Mlsl,
            ..Default::default()
        },
        MultistartOptions {
            local_solver: Box::new(PointSolver::Sampling(Default::default())),
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
    }
}
