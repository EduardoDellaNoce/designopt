//! Natural evolution strategies on bounded and constrained problems.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use designopt_point::{EvaluationBudget, EvaluationLedger, RowBatchObjective};
use nalgebra::{Matrix2, Vector2};
use ndarray::{Array1, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// A rejected residual invalidates a finite objective, even when selection prioritizes feasibility.
#[test]
fn rejected_constraints_supply_no_finite_candidate() -> Result<()> {
    for upper in [0.0, 1.0] {
        let bounds = DesignBox::new(array![0.0], array![upper])?;
        let mut objective = |_: ArrayView1<'_, f64>| Ok(1.0);
        let mut residual =
            |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![f64::INFINITY], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?
                .with_rejection();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let result = natural_evolution_strategy(
            &mut problem,
            Some(array![[0.0]].view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &NaturalEvolutionStrategyOptions {
                max_iterations: 1,
                ..Default::default()
            },
            &Default::default(),
            &mut PopulationCallbacks::default(),
            None,
        )?;
        assert_eq!(
            result.solver_status,
            FeasiblePopulationStop::NoFiniteCandidate
        );
        assert!(!result.success);
    }
    Ok(())
}

/// Read the distribution that generated one recorded population and its update.
fn distribution(record: &FeasiblePopulationIteration) -> &NaturalEvolutionStrategyIteration {
    let Some(PopulationDetails::NaturalEvolutionStrategy(details)) = &record.details else {
        panic!("missing natural evolution strategy evidence")
    };
    details
}

/// A fixed domain and equal ranks give deterministic results for either random generator.
#[test]
fn fixed_boxes_and_ties_match_designoptpy() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G104-natural-evolution-strategy.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let input = &case["options"];
        let mut options = NaturalEvolutionStrategyOptions {
            population_size: serde_json::from_value(input["population_size"].clone()).unwrap(),
            ..Default::default()
        };
        if let Some(error) = case["error"].as_str() {
            assert!(options.validate().unwrap_err().to_string().contains(error));
            continue;
        }
        options.covariance = serde_json::from_value(input["covariance"].clone()).unwrap();
        options.max_evaluations = serde_json::from_value(input["max_evaluations"].clone()).unwrap();
        let vector = |key: &str| {
            Array1::from_vec(serde_json::from_value(case["problem"][key].clone()).unwrap())
        };
        let bounds = DesignBox::new(vector("lower"), vector("upper")).unwrap();
        let result = natural_evolution_strategy(
            &mut PopulationProblem::new(&mut |_: ArrayView1<'_, f64>| Ok(1.0), &bounds),
            Some(vector("initial_design").insert_axis(Axis(0)).view()),
            &mut ChaCha8Rng::seed_from_u64(5),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(result.qualification_available, options.max_evaluations != 0);
        assert_eq!(
            result.objective_value,
            (options.max_evaluations != 0).then_some(1.0)
        );
        assert_eq!(json!(result.point.unwrap().to_vec()), case["point"]);
        if let Some(record) = result.history.first() {
            let update = distribution(record);
            assert_eq!(update.step_size, case["step_size"]);
            assert_eq!(json!(update.mean.to_vec()), case["mean"]);
            assert_eq!(json!(update.utilities.to_vec()), case["utilities"]);
            let shape = &update.shape_factor;
            let actual = if shape.ndim() == 1 {
                json!(shape.as_slice().unwrap())
            } else {
                json!(
                    shape
                        .outer_iter()
                        .map(|row| row.as_slice().unwrap().to_vec())
                        .collect::<Vec<_>>()
                )
            };
            assert_eq!(actual, case["shape_factor"]);
        }
    }
}

/// Compare the first updates to the combined exponential in Wierstra et al. (2014).
#[test]
fn gaussian_updates_and_bounded_sphere_search() {
    let bounds = DesignBox::new(array![-2., 0., -2.], array![2., 0., 2.]).unwrap();
    for covariance in NaturalEvolutionCovariance::ALL {
        let options = NaturalEvolutionStrategyOptions {
            covariance,
            max_iterations: 140,
            ..Default::default()
        };
        let result = natural_evolution_strategy(
            &mut PopulationProblem::new(
                &mut |x: ArrayView1<'_, f64>| -> Result<f64> {
                    assert_eq!(x[1], 0.);
                    assert!(x.iter().all(|v| v.abs() <= 2.));
                    Ok(x.dot(&x))
                },
                &bounds,
            ),
            Some(array![[1., 0., -1.]].view()),
            &mut ChaCha8Rng::seed_from_u64(5),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
        assert!(!result.success && result.objective_value.unwrap() < 1e-8);
        assert_eq!(result.counts.objective, 1 + 6 * options.max_iterations);
        let mut factor = Matrix2::<f64>::identity() * options.initial_step_size;
        let mut mean = Vector2::new(0.75, 0.25);
        for generation in result.history.iter().take(3) {
            let update = distribution(generation);
            assert_eq!(update.free_indices, [0, 2]);
            assert!(update.utilities.sum().abs() < 1e-14);
            let rows = generation.population.as_ref().unwrap();
            let mut ranks: Vec<usize> = (0..rows.len()).collect();
            ranks.sort_by(|&i, &j| {
                rows[i]
                    .objective_value
                    .unwrap()
                    .total_cmp(&rows[j].objective_value.unwrap())
            });
            let weights = [4.0_f64.ln(), 2.0_f64.ln(), (4.0_f64 / 3.0).ln(), 0., 0., 0.];
            let total = weights.iter().sum::<f64>();
            for (i, weight) in ranks.into_iter().zip(weights) {
                assert!((update.utilities[i] - (weight / total - 1.0 / 6.0)).abs() < 1e-14);
            }
            let mut gradient = Matrix2::<f64>::zeros();
            for (row, &weight) in update
                .natural_samples
                .rows()
                .into_iter()
                .zip(&update.utilities)
            {
                let z = Vector2::new(row[0], row[1]);
                mean += weight * (factor * z);
                gradient += weight * (z * z.transpose() - Matrix2::identity());
            }
            let rate = (3.0 + 2.0_f64.ln()) / (5.0 * 2.0_f64.sqrt());
            let shape = &update.shape_factor;
            let observed = match covariance {
                NaturalEvolutionCovariance::Full => {
                    factor *= (0.5 * rate * 1.5 * gradient).exp();
                    Matrix2::from_fn(|i, j| shape[[i, j]])
                }
                NaturalEvolutionCovariance::Separable => {
                    factor *= Matrix2::from_diagonal(
                        &gradient.diagonal().map(|v| (0.5 * rate * v).exp()),
                    );
                    Matrix2::from_diagonal(&Vector2::new(shape[0], shape[1]))
                }
            };
            assert!((factor - update.step_size * observed).norm() < 1e-12);
            assert!(
                (mean - Vector2::from_column_slice(update.mean.as_slice().unwrap())).norm() < 1e-12
            );
        }
    }
}

/// A shared cap denies a whole generation and preserves the accepted constraint observation.
#[test]
fn denied_generation_keeps_the_observation() {
    let bounds = DesignBox::new(array![-1.], array![1.]).unwrap();
    let mut batches = Vec::new();
    let mut objective = RowBatchObjective::new(|rows| {
        batches.push(rows.nrows());
        Ok(rows.column(0).mapv(|x| x * x))
    });
    let mut calls = 0;
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(array![if calls == 3 { -0.5 } else { 1.0 }], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = NaturalEvolutionStrategyOptions {
        evaluation_ledger: Some(EvaluationLedger::new(EvaluationBudget { total: Some(17) })),
        ..Default::default()
    };
    let feasibility = PopulationFeasibilityOptions {
        retain_evaluations: true,
        ..Default::default()
    };
    let result = natural_evolution_strategy(
        &mut problem,
        Some(array![[0.]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &feasibility,
        &mut Default::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(batches, [1, 4]);
    assert_eq!(result.counts.objective_batches, 2);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.counts.constraints, 5);
    assert!(result.feasible && !result.success);
    assert_eq!(
        result.point.unwrap(),
        result.final_population.unwrap()[1].point
    );
    assert_eq!(
        result.best_feasible.unwrap().residuals.inequality,
        array![-0.5]
    );
    assert_eq!(
        result.final_evaluation.unwrap().objective,
        result.objective_value.unwrap()
    );
}

/// A rejected generation gives no update, even if its residuals beat the finite incumbent.
#[test]
fn finite_merit_precedes_constraint_ranking() {
    let bounds = DesignBox::new(array![-1.], array![1.]).unwrap();
    let mut calls = 0;
    let mut objective = |_: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(if calls == 3 { 2.0 } else { f64::INFINITY })
    };
    let mut observed = 0;
    let mut residuals = |_: ArrayView1<'_, f64>| {
        observed += 1;
        ConstraintResiduals::new(array![if observed == 3 { 1.0 } else { -1.0 }], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = NaturalEvolutionStrategyOptions {
        invalid_objective: InvalidObjectivePolicy::PositiveInfinity,
        ..Default::default()
    };
    let mut completed = vec![];
    let result = natural_evolution_strategy(
        &mut problem,
        Some(array![[0.]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &Default::default(),
        &mut Default::default(),
        Some(&mut |record| {
            completed.push(record.iteration);
            false
        }),
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::NoFiniteCandidate);
    assert_eq!(result.objective_value, Some(2.0));
    assert_eq!(result.constraint_violation, Some(1.0));
    assert!(!result.feasible && !result.success);
    assert_eq!(completed, [1]);
    assert_eq!(result.counts.objective, 9);
    assert!(distribution(&result.history[0]).utilities[1] > 0.0);
}
