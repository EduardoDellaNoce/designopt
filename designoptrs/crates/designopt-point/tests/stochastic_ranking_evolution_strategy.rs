//! Stochastic parent ranking and retention of independent observation evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, RowBatchConstraints,
};
use designopt_point::population::*;
use designopt_point::{OptimizationStatus, RowBatchObjective};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// The two probability endpoints select different parents but keep the same feasible witness.
#[test]
fn differential_trials_follow_the_selected_parents() -> Result<()> {
    let vector: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G103-stochastic-ranking-evolution-strategy.json"
    ))
    .unwrap();
    let coordinates = |name: &str| {
        serde_json::from_value::<Vec<f64>>(vector[name].clone())
            .unwrap()
            .into()
    };
    let bounds = DesignBox::new(coordinates("lower"), coordinates("upper"))?;
    let n = vector["initial_design"].as_array().unwrap().len();
    let initial = Array2::from_shape_fn((n, 2), |(i, j)| {
        vector["initial_design"][i][j].as_f64().unwrap()
    });
    for case in vector["cases"].as_array().unwrap() {
        let mut objective =
            RowBatchObjective::new(|rows: ArrayView2<'_, f64>| Ok(rows.column(0).to_owned()));
        let mut residuals = RowBatchConstraints::new(|rows: ArrayView2<'_, f64>| {
            rows.rows()
                .into_iter()
                .map(|x| ConstraintResiduals::new(array![2.0 - x[0]], array![]))
                .collect()
        });
        let tolerance = vector["constraint_tolerance"].as_f64().unwrap();
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, tolerance)?,
        )?;
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let options = StochasticRankingEvolutionStrategyOptions {
            population: PopulationOptions {
                population_size: n,
                max_iterations: vector["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: Some(vector["max_evaluations"].as_u64().unwrap() as usize),
                ..Default::default()
            },
            parent_count: Some(vector["parent_count"].as_u64().unwrap() as usize),
            objective_probability: case["objective_probability"].as_f64().unwrap(),
            ..Default::default()
        };
        let result = stochastic_ranking_evolution_strategy(
            &mut problem,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(3),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )?;
        assert_eq!(vector["status"], result.public_status().as_str());
        assert_eq!(vector["objective_value"], result.objective_value.unwrap());
        assert_eq!(vector["counts"]["objective"], result.counts.objective);
        assert_eq!(vector["counts"]["constraints"], result.counts.constraints);
        assert_eq!(
            (
                result.counts.objective_batches,
                result.counts.constraint_batches
            ),
            (2, 2)
        );
        let Some(PopulationDetails::StochasticRankingEvolutionStrategy(step)) =
            &result.history[0].details
        else {
            panic!("missing step sizes and parents")
        };
        assert_eq!(json!(step.selected_indices), case["selected_indices"]);
        let children = result.history[0].population.as_ref().unwrap();
        for (row, trial) in case["differential_trials"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            assert!((children[row].point[0] - trial.as_f64().unwrap()).abs() < 1e-14);
            assert_eq!(step.step_sizes[[row, 0]], 20.0);
        }
        assert!(
            children
                .iter()
                .all(|row| row.point[1] == 1.0 && row.domain_feasible)
        );
    }
    Ok(())
}

/// A fixed box with an empty start needs one observation, including at the exact cap.
#[test]
fn fixed_box_never_claims_convergence() -> Result<()> {
    let bounds = DesignBox::new(array![2.0], array![2.0])?;
    let empty = Array2::zeros((0, 1));
    for (cap, expected) in [
        (0, OptimizationStatus::MaxEvaluations),
        (1, OptimizationStatus::MaxEvaluations),
        (2, OptimizationStatus::EvaluationsCompleted),
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let mut options = StochasticRankingEvolutionStrategyOptions::default();
        options.population.max_evaluations = Some(cap);
        let result = stochastic_ranking_evolution_strategy(
            &mut problem,
            Some(empty.view()),
            &mut ChaCha8Rng::seed_from_u64(3),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )?;
        assert_eq!(result.public_status(), expected);
        assert_eq!(result.counts.objective, cap.min(1));
        assert_eq!(result.objective_value, (cap > 0).then_some(2.0));
        assert!(!result.success && result.n_iterations == 0);
    }
    Ok(())
}

/// A denied generation must preserve the observation with least Euclidean excess.
#[test]
fn incumbent_uses_all_residuals_and_their_tolerances() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![1.0 + x[0] / 4.0], array![(x[0] - 1.0).abs() + 1.0])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::new(array![0.0], array![1.0])?,
    )?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = StochasticRankingEvolutionStrategyOptions::default();
    options.population.population_size = 3;
    options.population.max_evaluations = Some(6);
    let feasibility = PopulationFeasibilityOptions {
        retain_evaluations: true,
        ..Default::default()
    };
    let result = stochastic_ranking_evolution_strategy(
        &mut problem,
        Some(array![[0.0], [1.0], [2.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &feasibility,
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert!(!result.feasible && !result.success);
    assert_eq!(result.point, Some(array![1.0]));
    assert_eq!(
        result
            .final_evaluation
            .unwrap()
            .constraints
            .unwrap()
            .inequality,
        array![1.25]
    );
    assert_eq!(result.counts.total(), 6);
    Ok(())
}

/// The two active g06 circles meet at the minimum in Runarsson and Yao (2000), appendix.
#[test]
fn isres_finds_the_narrow_g06_feasible_region() -> Result<()> {
    let bounds = DesignBox::new(array![13.0, 0.0], array![100.0, 100.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 10.0).powi(3) + (x[1] - 20.0).powi(3));
    let mut residuals = |x: ArrayView1<'_, f64>| {
        let y = (x[1] - 5.0).powi(2);
        ConstraintResiduals::new(
            array![
                100.0 - (x[0] - 5.0).powi(2) - y,
                (x[0] - 6.0).powi(2) + y - 82.81
            ],
            array![],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(2, 0, 0.0)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = StochasticRankingEvolutionStrategyOptions::default();
    options.population.population_size = 112;
    options.population.max_iterations = 300;
    options.population.history.retain = false;
    let result = stochastic_ranking_evolution_strategy(
        &mut problem,
        Some(array![[50.0, 50.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert!(result.feasible && !result.success);
    assert!(
        (result.objective_value.unwrap() + 6961.81388).abs() < 0.1,
        "{:?}",
        result.objective_value
    );
    Ok(())
}

/// Runarsson and Yao (2000), Table II, report 0.750 for the g11 equality band.
#[test]
fn both_variants_reach_the_g11_equality_band() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    for variant in StochasticRankingVariant::ALL {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) + (x[1] - 1.0).powi(2));
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![], array![x[1] - x[0].powi(2)])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(0, 1, 1e-4)?)?;
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let options = StochasticRankingEvolutionStrategyOptions {
            variant,
            population: PopulationOptions {
                population_size: 80,
                max_iterations: 200,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut seen = 0;
        let result = stochastic_ranking_evolution_strategy(
            &mut problem,
            Some(array![[-0.5, -0.5]].view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &options,
            &Default::default(),
            &mut Default::default(),
            Some(&mut |record| {
                seen += 1;
                assert_eq!(seen, record.iteration);
                seen == 180
            }),
        )?;
        assert_eq!(result.status, FeasiblePopulationStop::Stopped);
        assert!(result.feasible && !result.success);
        assert!(
            (result.objective_value.unwrap() - 0.75).abs() < 0.005,
            "{variant:?} {:?}",
            result.objective_value
        );
    }
    Ok(())
}
