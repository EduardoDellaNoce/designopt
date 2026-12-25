//! Check scalar transformation formulas, archive evidence and shared model row limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::zdt;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, RowBatchConstraints,
};
use designopt_point::population::RowBatchMultiObjective;
use designopt_point::scalarized_pareto_front::{
    ScalarizationMethod, ScalarizedParetoFrontOptions, VectorProblem, achievement_problem,
    chebyshev_problem, epsilon_constraint_problem, scalarized_pareto_front,
};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis, array};
use serde_json::Value;
use std::cell::Cell;

/// Count a transformed callback even when the initial probe used the last original row.
#[test]
fn interrupted_payoff_reports_the_invoked_callback() -> Result<()> {
    let fixture: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G111-scalarized-pareto-front.json"
    ))
    .unwrap();
    let case = &fixture["interrupted_payoff"];
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1. - x[0]]);
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(
        &mut objective,
        bounds,
        array![case["start"].as_f64().unwrap()].view(),
    );
    let options = ScalarizedParetoFrontOptions {
        max_evaluations: Some(case["max_evaluations"].as_u64().unwrap() as usize),
        ..Default::default()
    };
    let front = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(case["status"], front.status.as_str());
    assert_eq!(case["original_rows"], front.counts.objective);
    let run = &front.subproblems[0];
    assert_eq!(case["local_rows"], run.result.counts.objective);
    assert_eq!(case["local_batches"], run.result.counts.objective_batches);
    assert_eq!(case["local_counts_complete"], front.local_counts_complete);
    assert_eq!(run.local_counts_complete, front.local_counts_complete);
    assert_eq!(
        front.history[0].local_counts_complete,
        front.local_counts_complete
    );
    Ok(())
}

fn vector(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap()),
    )
}

/// Check different weighting conventions and the objective order after removing a primary column.
#[test]
fn scalarization_formulas_match_designoptpy() -> Result<()> {
    let fixture: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G111-scalarized-pareto-front.json"
    ))
    .unwrap();
    let mut identity = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
    let bounds = PointBounds::new(Array1::from_elem(3, -10.), Array1::from_elem(3, 10.))?;
    let mut problem = VectorProblem::new(&mut identity, bounds, array![0., 0., 0.].view());
    for row in fixture["cases"].as_array().unwrap() {
        let transform = match row["function"].as_str().unwrap() {
            "epsilon_constraint_problem" => epsilon_constraint_problem(
                vector(&row["epsilon"]).view(),
                row["primary"].as_u64().unwrap() as usize,
            ),
            "chebyshev_problem" => chebyshev_problem(
                vector(&row["ideal"]).view(),
                vector(&row["weights"]).view(),
                row["augmentation"].as_f64().unwrap(),
            ),
            "achievement_problem" => achievement_problem(
                vector(&row["reference"]).view(),
                vector(&row["weights"]).view(),
                row["augmentation"].as_f64().unwrap(),
            ),
            _ => panic!("unexpected scalarization"),
        };
        if row.get("error").is_some() {
            assert!(matches!(transform, Err(DesignOptError::InvalidInput(_))));
            continue;
        }
        transform?.with_problem(&mut problem, |scalar| {
            for (index, point) in row["points"].as_array().unwrap().iter().enumerate() {
                let x = vector(point);
                let value = scalar.objective.evaluate(x.view())?;
                assert!((value - row["objective"][index].as_f64().unwrap()).abs() < 1e-12);
                let residuals = scalar.constraints.as_mut().unwrap().evaluate(x.view())?;
                let expected = vector(&row["inequality"][index]);
                assert!(
                    (&residuals.inequality - expected)
                        .iter()
                        .all(|v| v.abs() < 1e-12)
                );
                assert!(residuals.equality.is_empty());
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Verify the observed endpoints and the distinct interior tradeoffs on the ZDT1 reference front.
#[test]
fn payoff_and_interior_points_match_zdt1() -> Result<()> {
    let mut f = |x: ArrayView1<'_, f64>| Ok(zdt(x.insert_axis(Axis(0)), 1)?.row(0).to_owned());
    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let mut problem = VectorProblem::new(&mut f, bounds, array![0.5, 0.].view());
    for method in [
        ScalarizationMethod::Chebyshev,
        ScalarizationMethod::Achievement,
        ScalarizationMethod::EpsilonConstraint,
    ] {
        let options = ScalarizedParetoFrontOptions {
            method,
            partitions: 2,
            ..Default::default()
        };
        let front = scalarized_pareto_front(&mut problem, &options, None)?;
        assert_eq!(front.status, OptimizationStatus::EvaluationsCompleted);
        assert!(!front.success && !front.budget_exhausted());
        assert_eq!(front.subproblems.len(), 5);
        assert!(front.local_counts_complete);
        assert!(
            (&front.payoff_table - array![[0., 1.], [1., 0.]])
                .iter()
                .all(|x| x.abs() < 1e-5),
            "{:?}",
            front.payoff_table
        );
        let middle = if method == ScalarizationMethod::EpsilonConstraint {
            0.25
        } else {
            (3. - 5.0_f64.sqrt()) / 2.
        };
        assert!(
            front
                .pareto_objectives
                .column(0)
                .iter()
                .any(|v| (v - middle).abs() < 1e-5),
            "{method:?} {:?}",
            front.pareto_objectives
        );
        for (i, &index) in front.archive_indices.iter().enumerate() {
            let row = &front.subproblems[index];
            assert_eq!(row.result.feasible, Some(true));
            assert!(!row.dominated_by_archive);
            let objectives = front.pareto_objectives.row(i);
            assert_eq!(row.objectives.as_ref().unwrap().view(), objectives);
            assert!((objectives[1] - (1. - objectives[0].sqrt())).abs() < 1e-5);
        }
        if method != ScalarizationMethod::EpsilonConstraint {
            assert!(
                front.subproblems[2..]
                    .iter()
                    .all(|row| row.parameters.iter().all(|p| *p > 0.))
            );
        }
    }
    Ok(())
}

/// Count the original rows even when the transformed residual calls both model channels.
#[test]
fn model_budget_counts_only_invoked_rows_and_wins_exact_ties() -> Result<()> {
    let calls = Cell::new([0usize; 4]);
    let mut f = RowBatchMultiObjective::new(|x: ArrayView2<'_, f64>| {
        let mut n = calls.get();
        n[0] += x.nrows();
        n[1] += 1;
        calls.set(n);
        Ok(ndarray::stack![Axis(1), x.column(0), 1. - &x.column(0)])
    });
    let mut g = RowBatchConstraints::new(|x: ArrayView2<'_, f64>| {
        let mut n = calls.get();
        n[2] += x.nrows();
        n[3] += 1;
        calls.set(n);
        x.rows()
            .into_iter()
            .map(|row| ConstraintResiduals::new(array![row[0] - 0.9], array![]))
            .collect()
    });
    let mut constraints =
        NonlinearConstraints::new(&mut g, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(&mut f, bounds, array![0.2].view());
    problem.constraints = Some(&mut constraints);
    let mut options = ScalarizedParetoFrontOptions {
        partitions: 1,
        ..Default::default()
    };
    let full = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(full.status, OptimizationStatus::EvaluationsCompleted);
    for (row, &i) in full
        .final_population_constraints
        .iter()
        .zip(&full.archive_indices)
    {
        assert_eq!(
            row.inequality,
            array![full.subproblems[i].result.point[0] - 0.9]
        );
    }
    let cap = full.counts.total();
    options.max_iterations = Some(full.n_iterations);
    let tied = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(tied.status, OptimizationStatus::MaxIterations);
    for limit in [0, 1, cap / 2, cap - 1, cap] {
        calls.set([0; 4]);
        problem.evaluation_budget = EvaluationBudget { total: Some(limit) };
        let front = scalarized_pareto_front(&mut problem, &options, None)?;
        assert_eq!(front.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(front.solver_status, front.status);
        assert!(front.budget_exhausted() && !front.success);
        let c = front.counts;
        assert_eq!(
            calls.get(),
            [
                c.objective,
                c.objective_batches,
                c.constraints,
                c.constraint_batches
            ]
        );
        assert!(c.total() <= limit);
        if limit == cap {
            assert_eq!(front.pareto_objectives, full.pareto_objectives);
            assert_eq!(c.total(), cap);
        }
        if limit == 0 {
            assert_eq!(front.feasible, None);
        }
    }
    Ok(())
}

/// Preserve payoff evidence and local statuses even when thinning drops an iteration.
#[test]
fn progress_can_stop_before_the_first_tradeoff() -> Result<()> {
    let mut f = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1. - x[0]]);
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(&mut f, bounds, array![0.2].view());
    let mut options = ScalarizedParetoFrontOptions {
        history_limit: Some(1),
        ..Default::default()
    };
    let mut seen = Vec::new();
    let front = scalarized_pareto_front(
        &mut problem,
        &options,
        Some(&mut |record| {
            seen.push(record.status);
            record.iteration == 2
        }),
    )?;
    assert_eq!(front.status, OptimizationStatus::Stopped);
    assert_eq!(front.history.len(), 1);
    assert_eq!(front.history[0].iteration, 2);
    assert_eq!(
        seen,
        front
            .subproblems
            .iter()
            .map(|row| row.result.status)
            .collect::<Vec<_>>()
    );
    assert!(front.ideal.is_some());
    options.max_iterations = Some(2);
    options.max_evaluations = Some(front.counts.total());
    let tied = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(tied.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(tied.pareto_designs, front.pareto_designs);
    options.partitions = 0;
    assert!(options.validate().is_err());
    Ok(())
}
