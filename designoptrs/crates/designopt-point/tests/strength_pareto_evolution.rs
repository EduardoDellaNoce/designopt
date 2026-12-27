//! Strength Pareto evolution, from archive selection to final qualification.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_point::benchmarks::{pareto_reference_front, zdt};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use designopt_point::{EvaluationBudget, EvaluationLedger, OptimizationStatus};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Compare truncation, dominated fill, repeated observations and invalid capacity with DesignOptPy.
#[test]
fn designoptpy_archive_selection() {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G108-strength-pareto-evolution.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0., 0.], array![8., 8.]).unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let rows: Vec<[f64; 2]> = serde_json::from_value(case["initial_design"].clone()).unwrap();
        let options = &case["options"];
        let controls = StrengthParetoEvolutionOptions {
            population_size: serde_json::from_value(options["population_size"].clone()).unwrap(),
            archive_size: serde_json::from_value(options["archive_size"].clone()).unwrap(),
            max_iterations: serde_json::from_value(options["max_iterations"].clone()).unwrap(),
            ..Default::default()
        };
        let mut identity = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
        let result = strength_pareto_evolution(
            &mut ParetoProblem::new(&mut identity, &bounds),
            Some(Array2::from(rows).view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &controls,
            None,
        );
        if case["error"].is_string() {
            assert!(result.unwrap_err().to_string().contains("archive_size"));
            continue;
        }
        let result = result.unwrap();
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        for (actual, key) in [
            (&result.archive, "pareto_designs"),
            (
                result.final_population.as_ref().unwrap(),
                "final_population",
            ),
        ] {
            let expected: Vec<[f64; 2]> = serde_json::from_value(case[key].clone()).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (row, want) in actual.iter().zip(expected) {
                assert_eq!(row.point.to_vec(), want);
            }
        }
    }
}

/// Dominated parents can reproduce, but only members of the selected mating archive can do so.
#[test]
fn fitness_counts_every_copy_in_the_union() {
    let bounds = DesignBox::new(array![0., 0.], array![4., 5.]).unwrap();
    let initial = array![[0., 0.], [1., 3.], [4., 1.], [2., 4.], [3., 5.]];
    let mut identity = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
    let options = StrengthParetoEvolutionOptions {
        population_size: 5,
        archive_size: Some(2),
        crossover_rate: 0.,
        mutation_rate: 0.,
        retain_pool: true,
        max_iterations: 1,
        ..Default::default()
    };
    let result = strength_pareto_evolution(
        &mut ParetoProblem::new(&mut identity, &bounds),
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )
    .unwrap();
    let step = &result.history[0];
    let pool = step.pool.as_ref().unwrap();
    assert_eq!(pool.len(), 7);
    let best = pool.iter().filter(|row| row.point[0] == 0.).count();
    for (i, row) in pool.iter().enumerate() {
        assert!(row.point == initial.row(0) || row.point == initial.row(2));
        let dominates = row.point[0] == 0.;
        let copies = if dominates { best } else { 7 - best };
        let strength = if dominates { 7 - best } else { 0 };
        let raw = if dominates { 0 } else { best * (7 - best) };
        let density = if copies >= 3 {
            0.5
        } else {
            1. / (2. + 17.0_f64.sqrt())
        };
        assert_eq!(step.strength.as_ref().unwrap()[i], strength);
        assert_eq!(step.raw_fitness.as_ref().unwrap()[i], raw);
        assert!((step.density.as_ref().unwrap()[i] - density).abs() < 1e-14);
    }
    assert_eq!(result.archive.len(), 1);
    assert_eq!(result.archive[0].point, initial.row(0));
}

/// The seeded search keeps the Zitzler-Deb-Thiele extremes and finds interior tradeoffs.
#[test]
fn seeded_front_agrees_with_zdt1() {
    let bounds = DesignBox::new(array![0., 0.], array![1., 1.]).unwrap();
    let mut objective = RowBatchMultiObjective::new(|x: ArrayView2<'_, f64>| zdt(x, 1));
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    let mut calls = Vec::new();
    let options = StrengthParetoEvolutionOptions {
        population_size: 24,
        archive_size: Some(12),
        history: PopulationHistoryOptions {
            stride: 3,
            limit: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut search = || {
        strength_pareto_evolution(
            &mut problem,
            Some(array![[0., 0.], [1., 0.]].view()),
            &mut ChaCha8Rng::seed_from_u64(71),
            &options,
            Some(&mut |record| {
                calls.push(record.iteration);
                record.iteration == 40
            }),
        )
        .unwrap()
    };
    let result = search();
    let replay = search();
    assert_eq!(calls.len(), 80);
    assert_eq!(result.status, FeasiblePopulationStop::Stopped);
    assert!(result.feasible && !result.success);
    assert_eq!(result.counts.objective, 41 * 24);
    assert_eq!(result.counts.objective_batches, 41);
    assert_eq!(result.history.len(), 2);
    assert_eq!(result.history[0].iteration, 39);
    let mut positions = Vec::new();
    assert_eq!(result.archive.len(), replay.archive.len());
    for (row, other) in result.archive.iter().zip(replay.archive) {
        assert_eq!(row.point, other.point);
        let x = row.point[0];
        positions.push(x);
        let expected = pareto_reference_front("ZDT1", array![[x]].view()).unwrap();
        let observed = row.objectives.as_ref().unwrap();
        assert!((observed[1] - expected[[0, 1]]).abs() < 1e-3);
    }
    assert!(positions.contains(&0.) && positions.contains(&1.));
    assert!(positions.iter().any(|x| (0.3..0.7).contains(x)));
}

/// Initial and final budget denials retain distinct evidence and the original search status.
#[test]
fn archive_verification_respects_shared_budget_and_witnesses() {
    let bounds = DesignBox::new(array![0.], array![3.]).unwrap();
    for budget in [0, 8, 11] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], -x[0]]);
        let mut rows = 0;
        let mut residual = |x: ArrayView1<'_, f64>| {
            rows += 1;
            let limit = if rows <= 4 { 1.25 } else { 0.25 };
            ConstraintResiduals::new(array![x[0] - limit], array![])
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residual,
            ConstraintTolerances::uniform(1, 0, 0.75).unwrap(),
        )
        .unwrap();
        let mut problem = ParetoProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let ledger = EvaluationLedger::new(EvaluationBudget {
            total: Some(budget),
        });
        let options = StrengthParetoEvolutionOptions {
            population_size: 4,
            max_iterations: 0,
            evaluation_ledger: Some(ledger.clone()),
            ..Default::default()
        };
        let result = strength_pareto_evolution(
            &mut problem,
            Some(array![[0.1], [1.3], [2.4], [3.]].view()),
            &mut ChaCha8Rng::seed_from_u64(71),
            &options,
            None,
        )
        .unwrap();
        assert_eq!(result.counts.total(), budget);
        assert_eq!(ledger.counts().total(), budget);
        assert_eq!(result.counts.constraints, rows);
        assert!(!result.success);
        if budget < 11 {
            assert_eq!(result.public_status(), OptimizationStatus::MaxEvaluations);
            assert!(!result.qualification_available);
            assert_eq!(result.constraint_violation, None);
        }
        if budget == 0 {
            assert!(result.archive.is_empty());
            continue;
        }
        assert_eq!(result.solver_status, FeasiblePopulationStop::MaxIterations);
        assert_eq!(result.observed_archive.len(), 3);
        for row in result.final_population.unwrap() {
            assert_eq!(row.point[0].fract(), 0.);
            assert_eq!(row.residuals.inequality[0], row.point[0] - 1.25);
        }
        if budget == 11 {
            assert_eq!(result.archive.len(), 2);
            assert_eq!(result.constraint_violation, Some(0.75));
            assert_eq!(result.verification_rejections[0].point, array![2.]);
        }
    }
}

/// A denied child batch leaves the last complete generation intact, including its observations.
#[test]
fn interrupted_generation_preserves_the_mating_archive() {
    let bounds = DesignBox::new(array![0.], array![1.]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], -x[0]]);
    let options = StrengthParetoEvolutionOptions {
        population_size: 4,
        archive_size: Some(2),
        max_evaluations: Some(9),
        ..Default::default()
    };
    let result = strength_pareto_evolution(
        &mut ParetoProblem::new(&mut objective, &bounds),
        Some(array![[0.], [1.]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.public_status(), OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective, 8);
    assert_eq!(result.n_iterations, 1);
    assert!(result.feasible && !result.success);
    let last = result.history[0].population.as_ref().unwrap();
    let final_rows = result.final_population.unwrap();
    assert_eq!(final_rows.len(), 2);
    for (row, recorded) in final_rows.iter().zip(last) {
        assert_eq!(row.point, recorded.point);
        assert_eq!(row.objectives, recorded.objectives);
    }
}
