//! Protect the raw constraint-violation scalar of the result records and the workflow envelope.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::bayesian::BayesianOptions;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, FeasibleStartOptions, NonlinearConstraints,
    SequentialOptions, feasible_start, sequential_quadratic_programming,
};
use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
use designopt_point::population::{
    DifferentialEvolutionOptions, DirectSamplingOptions, ParetoProblem, ParetoSearchOptions,
    PopulationFeasibilityOptions, PopulationOptions, PopulationProblem, SamplingOutsidePolicy,
    differential_evolution_with_domain, pareto_search_with_domain,
};
use designopt_point::workflow::{
    BayesianSolver, PointProblem, PointSolver, SamplingSolver, SolveResult, SolverDetails,
    SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{
    ConstrainedPatternSearchOptions, EvaluationBudget, OptimizationStatus, PointBounds,
    pattern_search_with_constraints,
};
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the residual of `0.5 - x0 <= 0`.
fn lower_limit(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![0.5 - x[0]], array![])
}

/// Return the source of `0.5 - x0 <= 0` with tolerance `1e-6`.
fn limit_source(
    callback: &mut dyn designopt_point::constrained::ConstraintCallback,
) -> NonlinearConstraints<'_> {
    NonlinearConstraints::new(callback, ConstraintTolerances::uniform(1, 0, 1e-6).unwrap()).unwrap()
}

/// SQP reports the raw excess of its witness, and `None` without a verdict.
///
/// Minimize `x` subject to `0.5 - x <= 0` on `[0, 2]` from `1.5`: the value equals
/// `max(0.5 - x, 0)` of `final_constraints` and is at most the tolerance `1e-6`. A budget of zero
/// rows gives no verdict and no value. Regression: the field is missing, measured from another
/// observation, or reported without a verdict.
#[test]
fn constrained_result_reports_the_raw_excess_of_its_witness() {
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = lower_limit;
    let mut constraints = limit_source(&mut residuals);
    let result = sequential_quadratic_programming(
        &mut objective,
        array![1.5].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )
    .unwrap();
    let witness = result.final_constraints.as_ref().unwrap();
    assert_eq!(
        result.constraint_violation,
        Some(witness.inequality[0].max(0.0))
    );
    assert!(result.constraint_violation.unwrap() <= 1e-6);

    let mut options = SequentialOptions::default();
    options.common.max_evaluations = Some(0);
    let denied = sequential_quadratic_programming(
        &mut objective,
        array![1.5].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(denied.feasible, None);
    assert_eq!(denied.constraint_violation, None);
}

/// Pattern search, Nelder-Mead, and feasible-start recovery report the raw excess of their
/// retained residuals.
///
/// The same constraint on `[0, 2]`: the constrained pattern search and the constrained
/// Nelder-Mead give `final_constraints.violation()`, an unconstrained Nelder-Mead gives `0.0`, and
/// recovery from the infeasible start `0` gives the violation of its final residuals. The
/// tolerance-adjusted pattern-search `violation` stays a separate field. Regression: a field
/// that ignores its own residual record, or a missing zero for a run without constraints.
#[test]
fn local_results_report_the_raw_excess_of_their_residuals() {
    let box_bounds = DesignBox::new(array![0.0], array![2.0]).unwrap();
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };

    let mut residuals = lower_limit;
    let mut constraints = limit_source(&mut residuals);
    let pattern = pattern_search_with_constraints(
        &mut objective,
        array![1.5].view(),
        &box_bounds,
        &mut constraints,
        &ConstrainedPatternSearchOptions::default(),
        None,
    )
    .unwrap();
    let retained = pattern.final_constraints.as_ref().unwrap();
    assert_eq!(pattern.constraint_violation, Some(retained.violation()));

    let simplex = nelder_mead(
        &mut objective,
        array![1.5].view(),
        &bounds,
        Some(&mut constraints),
        &NelderMeadOptions::default(),
        None,
    )
    .unwrap();
    let retained = simplex.final_constraints.as_ref().unwrap();
    assert_eq!(simplex.constraint_violation, Some(retained.violation()));
    let unconstrained = nelder_mead(
        &mut objective,
        array![1.5].view(),
        &bounds,
        None,
        &NelderMeadOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(unconstrained.constraint_violation, Some(0.0));

    let recovery = feasible_start(
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &FeasibleStartOptions {
            random_restarts: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let checked = recovery.constraints.as_ref().unwrap();
    assert_eq!(recovery.constraint_violation, Some(checked.violation()));
}

/// Population and Pareto results report the raw excess of the returned point or archive.
///
/// Differential evolution minimizes `x0` subject to `0.5 - x0 <= 0` on `[0, 2]`: the value is
/// the `raw_violation` of the candidate at `point`. Pareto search minimizes `(x0, 2 - x0)` under
/// the same constraint: the value is the largest `raw_violation` of the archive rows, recomputed
/// from their residuals. Regression: the scalar is missing, or it reads another candidate.
#[test]
fn population_results_report_the_raw_excess_of_their_returned_rows() {
    let bounds = DesignBox::new(array![0.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = lower_limit;
    let mut constraints = limit_source(&mut residuals);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = differential_evolution_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 8,
                max_iterations: 10,
                ..Default::default()
            },
            ..Default::default()
        },
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    let point = result.point.as_ref().unwrap();
    let candidate = result
        .best_feasible
        .iter()
        .chain(&result.best_violation)
        .find(|candidate| candidate.point == *point)
        .unwrap();
    assert_eq!(result.constraint_violation, Some(candidate.raw_violation));

    let mut objectives =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 2.0 - x[0]]) };
    let mut residuals = lower_limit;
    let mut constraints = limit_source(&mut residuals);
    let mut problem = ParetoProblem::new(&mut objectives, &bounds);
    problem.constraints = Some(&mut constraints);
    let pareto = pareto_search_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &ParetoSearchOptions {
            population_size: 8,
            max_iterations: 5,
            ..Default::default()
        },
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert!(!pareto.archive.is_empty());
    let largest = pareto
        .archive
        .iter()
        .map(|row| row.residuals.violation())
        .fold(0.0, f64::max);
    assert_eq!(pareto.constraint_violation, Some(largest));
}

/// A sweep row outside the box reports its bound excess with its infeasible verdict.
///
/// Direct sampling with `outside_points = Sweep` evaluates `x = 2` on `[0, 1]` without
/// constraints: the native result and the workflow envelope give `feasible == false` and the
/// bound excess `1.0`, as DesignOptPy does. Regression: the value reads only the residuals and
/// reports `0.0` for a design that the verdict rejects.
#[test]
fn sweep_row_outside_the_box_reports_its_bound_excess() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    let sampling = PointSolver::Sampling(SamplingSolver {
        points: Some(array![[2.0]]),
        direct: DirectSamplingOptions {
            outside_points: SamplingOutsidePolicy::Sweep,
        },
        ..Default::default()
    });
    let result = solve(
        &mut problem,
        SolverSelection::Native(&sampling),
        &WorkflowOptions::default(),
    )
    .unwrap();
    assert_eq!(result.point, array![2.0]);
    assert_eq!(result.feasible, Some(false));
    assert_eq!(result.constraint_violation, Some(1.0));
    let SolverDetails::Population(native) = &result.details else {
        panic!("sampling keeps its population record");
    };
    assert!(!native.feasible);
    assert_eq!(native.constraint_violation, Some(1.0));
}

/// The workflow envelope copies a native value, and its own checks measure their evidence.
///
/// Sampling of `x = 0.4999995` under `0.5 - x <= 0` (tolerance `1e-6`) reports the native value
/// `5e-7` (absolute tolerance `1e-12`) with `feasible == Some(true)`. A budget of zero rows gives
/// `None`. A custom solver that returns `x = 2.5` outside `[0, 2]` is infeasible without a query,
/// and its value is the bound excess `0.5`, a lower bound. Regression: the envelope drops the
/// native value, or a workflow check reports a value without its evidence.
#[test]
fn solve_result_reports_the_evidence_of_its_verdict() {
    let run = |solver: SolverSelection<'_>, budget: Option<usize>| -> (SolveResult, usize) {
        let mut calls = 0_usize;
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            calls += 1;
            lower_limit(x)
        };
        let mut constraints = limit_source(&mut residuals);
        let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
        problem.constraints = Some(&mut constraints);
        problem.evaluation_budget = EvaluationBudget { total: budget };
        let result = solve(&mut problem, solver, &WorkflowOptions::default()).unwrap();
        drop(problem);
        (result, calls)
    };
    let sampling = PointSolver::Sampling(SamplingSolver {
        points: Some(array![[0.4999995], [0.6]]),
        ..Default::default()
    });
    let (result, _) = run(SolverSelection::Native(&sampling), None);
    assert_eq!(result.point, array![0.4999995]);
    assert_eq!(result.feasible, Some(true));
    assert!((result.constraint_violation.unwrap() - 5e-7).abs() <= 1e-12);
    let (denied, _) = run(SolverSelection::Native(&sampling), Some(0));
    assert_eq!(denied.feasible, None);
    assert_eq!(denied.constraint_violation, None);

    let mut outside = |_: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let mut result = SolveResult::new(array![2.5], SolverDetails::Custom);
        result.objective_value = Some(2.5);
        result.status = OptimizationStatus::Converged;
        result.solver_status = OptimizationStatus::Converged;
        result.success = true;
        Ok(result)
    };
    let (result, calls) = run(SolverSelection::Custom(&mut outside), None);
    assert_eq!(result.feasible, Some(false));
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.constraint_violation, Some(0.5));
    assert_eq!(calls, 0);
}

/// The envelope copies the native value of the gradient methods and of Bayesian optimization.
///
/// `solve` runs steepest descent, limited-memory BFGS, and trust region with their default options,
/// and a short Bayesian optimization (three initial designs, no iteration), on `x` subject to
/// `0.5 - x <= 0` on `[0, 2]` from `1.0`. The default merit policy adds no constraint term, so the
/// gradient methods end infeasible at the lower bound. Each envelope keeps the verdict of its
/// native record, reports the `constraint_violation` of that record, and has a value exactly when
/// it has a verdict. Regression: the envelope of a variant whose record gained the field after the
/// envelope (the gradient variants and `PointSolver::Bayesian`) drops the native value.
#[test]
fn gradient_and_bayesian_envelopes_copy_the_native_violation() {
    let solvers = [
        PointSolver::from_name("steepest-descent").unwrap(),
        PointSolver::from_name("limited-memory-bfgs").unwrap(),
        PointSolver::from_name("trust-region").unwrap(),
        PointSolver::Bayesian(BayesianSolver {
            options: BayesianOptions {
                initial_evaluations: 3,
                max_iterations: 0,
                retain_surrogates: false,
                ..Default::default()
            },
            seed: 7,
        }),
    ];
    for solver in &solvers {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
        let mut residuals = lower_limit;
        let mut constraints = limit_source(&mut residuals);
        let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
        problem.constraints = Some(&mut constraints);
        let result = solve(
            &mut problem,
            SolverSelection::Native(solver),
            &WorkflowOptions::default(),
        )
        .unwrap();
        let (feasible, violation) = match &result.details {
            SolverDetails::Gradient(native) => (native.feasible, native.constraint_violation),
            SolverDetails::LimitedMemoryBfgs(native) => {
                (native.feasible, native.constraint_violation)
            }
            SolverDetails::TrustRegion(native) => (native.feasible, native.constraint_violation),
            SolverDetails::Bayesian(native) => (native.feasible, native.constraint_violation),
            other => panic!("{}: unexpected record {other:?}", solver.as_str()),
        };
        let name = solver.as_str();
        assert!(feasible.is_some(), "{name}: the native run has a verdict");
        assert_eq!(result.feasible, feasible, "{name}");
        assert_eq!(result.constraint_violation, violation, "{name}");
        assert_eq!(
            result.constraint_violation.is_some(),
            result.feasible.is_some(),
            "{name}"
        );
    }
}
