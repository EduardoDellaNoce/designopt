//! Check annealing laws, shared row limits and retained observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstraintResiduals, NonlinearConstraints, RowBatchConstraints,
};
use designopt_point::simulated_annealing::{
    AnnealingSchedule, AnnealingVisiting, SimulatedAnnealingOptions, simulated_annealing,
};
use designopt_point::workflow::{PointProblem, PointSolver};
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{ArrayView1, ArrayView2, array};
use serde_json::Value;

/// A fixed coordinate makes block timing and work independent of the random generator.
#[test]
fn fixed_box_matches_the_reference_schedule_and_caps() -> Result<()> {
    let vector: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G099-simulated-annealing.json"
    ))
    .unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let controls = &case["options"];
        let options = SimulatedAnnealingOptions {
            initial_temperature: controls["initial_temperature"].as_f64().unwrap(),
            cooling_rate: controls["cooling_rate"].as_f64().unwrap(),
            reanneal_ratio: controls["reanneal_ratio"].as_f64().unwrap(),
            block_size: controls["block_size"].as_u64().unwrap() as usize,
            max_iterations: controls["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: controls["max_evaluations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let mut objective =
            RowBatchObjective::new(|x: ArrayView2<'_, f64>| Ok(x.column(0).mapv(|v| v * v)));
        let mut residuals = RowBatchConstraints::new(|x: ArrayView2<'_, f64>| {
            x.rows()
                .into_iter()
                .map(|row| ConstraintResiduals::new(array![row[0] - 1.0], array![]))
                .collect()
        });
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
        let bounds = PointBounds::new(
            array![case["lower"][0].as_f64().unwrap()],
            array![case["upper"][0].as_f64().unwrap()],
        )?;
        let initial = array![case["initial_design"][0].as_f64().unwrap()];
        let mut problem = PointProblem::new(&mut objective, bounds, initial.view());
        problem.constraints = Some(&mut constraints);
        let outcome = simulated_annealing(&mut problem, &options, None);
        if case["error"].is_string() {
            assert!(outcome.unwrap_err().to_string().contains("block_size"));
            continue;
        }
        let result = outcome?;
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.solver_status, result.status);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.budget_exhausted, case["budget_exhausted"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.objective_value, case["objective_value"].as_f64());
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(result.counts.constraints, case["counts"]["constraints"]);
        assert_eq!(result.feasible, result.objective_value.map(|_| true));
        assert_eq!(result.history.len(), result.n_iterations);
        for (i, step) in result.history.iter().enumerate() {
            assert_eq!(step.temperature, case["temperature"][i]);
            assert_eq!(step.reannealed, case["reannealed"][i]);
            assert_eq!(step.acceptance_rate, 1.0);
            assert_eq!(step.current_point, initial);
        }
    }
    Ok(())
}

/// Approaching the Hock-Schittkowski 5 minimum cannot confer a global certificate.
#[test]
fn gaussian_search_approaches_the_reference_minimum() -> Result<()> {
    let reference = hock_schittkowski(5)?;
    let case = &reference.problem;
    let mut objective = |x: ArrayView1<'_, f64>| case.objective(x);
    let mut problem = PointProblem::new(
        &mut objective,
        case.bounds.clone(),
        case.initial_design.view(),
    );
    let options = SimulatedAnnealingOptions {
        seed: 1,
        block_size: 5,
        max_reanneals: 0,
        ..Default::default()
    };
    let result = simulated_annealing(&mut problem, &options, None)?;
    assert!((result.objective_value.unwrap() - reference.value).abs() < 1e-8);
    assert_eq!(result.status, OptimizationStatus::EvaluationsCompleted);
    assert!(!result.success && !result.budget_exhausted);
    assert!(
        result
            .history
            .windows(2)
            .all(|pair| pair[1].objective_value <= pair[0].objective_value)
    );
    Ok(())
}

/// Index two gives the Cauchy law with one common denominator and inverse-time cooling.
#[test]
fn fast_and_generalized_visits_agree_at_two() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| {
        assert_eq!(x[0], 3.0);
        assert!(x[1].abs() < 1.0 && x[2].abs() < 1.0);
        Ok(0.0)
    };
    let bounds = PointBounds::new(array![3., -1., -1.], array![3., 1., 1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![3., 0., 0.].view());
    let mut options = SimulatedAnnealingOptions {
        visiting: AnnealingVisiting::Cauchy,
        schedule: AnnealingSchedule::Tsallis,
        visiting_q: 2.0,
        step_scale: 1.0,
        max_iterations: 4,
        block_size: 6,
        seed: 6,
        ..Default::default()
    };
    let fast = simulated_annealing(&mut problem, &options, None)?;
    options.visiting = AnnealingVisiting::Tsallis;
    let generalized = simulated_annealing(&mut problem, &options, None)?;
    assert_eq!(fast.n_iterations, 4);
    for (a, b) in fast.history.iter().zip(&generalized.history) {
        assert_eq!(a.current_point, b.current_point);
        assert_eq!(a.temperature, 1.0 / a.iteration as f64);
        assert_eq!(a.acceptance_rate, 1.0);
    }
    Ok(())
}

/// A small uphill change moves the chain under Metropolis but exceeds the Tsallis cutoff.
#[test]
fn uphill_acceptance_changes_only_the_current_design() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(if x[0] == 0.0 { 0.0 } else { 0.1 });
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    let mut options = SimulatedAnnealingOptions {
        schedule: AnnealingSchedule::Logarithmic,
        block_size: 1,
        max_iterations: 4,
        seed: 3,
        ..Default::default()
    };
    let metropolis = simulated_annealing(&mut problem, &options, None)?;
    assert_eq!(metropolis.history.last().unwrap().current_objective, 0.1);
    assert_eq!(metropolis.objective_value, Some(0.0));
    assert_eq!(
        metropolis.history[1].temperature,
        2.0_f64.ln() / 3.0_f64.ln()
    );
    options.acceptance_q = -10.0;
    let restricted = simulated_annealing(&mut problem, &options, None)?;
    assert!(
        restricted
            .history
            .iter()
            .all(|block| block.acceptance_rate == 0.0)
    );
    Ok(())
}

/// A later rejection at the same design cannot change the accepted constraint witness.
#[test]
fn repeated_design_keeps_the_best_witness_and_reports_every_block() -> Result<()> {
    let mut values = [f64::INFINITY, 2.0, f64::INFINITY, 3.0].into_iter();
    let mut residuals = [1.0, -1.0, 1.0, 1.0].into_iter();
    let mut objective = |_: ArrayView1<'_, f64>| Ok(values.next().unwrap());
    let mut residual = |_: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![residuals.next().unwrap()], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?.with_rejection();
    let bounds = PointBounds::new(array![0.], array![0.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.constraints = Some(&mut constraints);
    problem.evaluation_budget.total = Some(8);
    let options = SimulatedAnnealingOptions {
        block_size: 1,
        history_limit: Some(1),
        retain_evaluations: true,
        ..Default::default()
    };
    let mut seen = Vec::new();
    let result = simulated_annealing(
        &mut problem,
        &options,
        Some(&mut |record| {
            seen.push(record.iteration);
            assert_eq!(record.counts.total(), 2 * (record.iteration + 1));
            record.iteration == 3
        }),
    )?;
    assert_eq!(seen, [1, 2, 3]);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.objective_value, Some(2.0));
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.constraint_violation, Some(0.0));
    assert_eq!(
        result.history[0].evaluation.as_ref().unwrap().constraints,
        result.final_constraints
    );
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.0]);
    assert_eq!(result.counts.total(), 8);
    Ok(())
}

/// A local minimum of the raw objective can worsen the outer merit with its multiplier.
#[test]
fn local_runs_reserve_the_outer_endpoint_and_keep_their_own_status() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.].view());
    problem.constraints = Some(&mut constraints);
    let options = SimulatedAnnealingOptions {
        block_size: 1,
        max_iterations: 1,
        step_scale: 0.025,
        evaluation: EvaluationOptions {
            inequality_lagrange: array![-1.5],
            ..Default::default()
        },
        local_solver: Some(Box::new(PointSolver::NelderMead(Default::default()))),
        ..Default::default()
    };
    let result = simulated_annealing(&mut problem, &options, None)?;
    let run = &result.local_runs[0];
    assert_eq!(run.result.status, OptimizationStatus::Converged);
    assert!(run.result.objective_value.unwrap() < 1e-10);
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.success);
    assert_eq!(result.point, run.start);
    let x = result.point[0];
    assert_eq!(result.objective_value, Some(x * x - 1.5 * (x - 1.0)));
    assert_eq!(result.counts.total(), run.counts.total() + 6);
    assert_eq!(result.counts.subproblems, 1 + run.counts.subproblems);
    problem.evaluation_budget.total = Some(10);
    let limited = simulated_annealing(&mut problem, &options, None)?;
    assert_eq!(limited.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(limited.counts.total(), 10);
    assert_eq!(limited.local_runs[0].counts.total(), 4);
    assert_eq!(
        limited.local_runs[0].result.status,
        OptimizationStatus::MaxEvaluations
    );
    assert_eq!(
        limited.final_constraints.unwrap().inequality,
        array![limited.point[0] - 1.0]
    );
    Ok(())
}

/// Invalid scales and nonlocal solvers fail before any callback, even at a zero budget.
#[test]
fn invalid_options_reject_unsupported_laws_and_local_solvers() {
    for (options, name) in [
        (
            SimulatedAnnealingOptions {
                visiting_q: 3.0,
                ..Default::default()
            },
            "visiting_q",
        ),
        (
            SimulatedAnnealingOptions {
                initial_temperature: f64::INFINITY,
                ..Default::default()
            },
            "initial_temperature",
        ),
        (
            SimulatedAnnealingOptions {
                local_solver: Some(Box::new(PointSolver::Sampling(Default::default()))),
                ..Default::default()
            },
            "local_solver",
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(name));
    }
}
