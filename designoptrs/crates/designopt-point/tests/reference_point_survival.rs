//! Preference ranking, clearing and feasibility in reference-point Pareto search.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

#[derive(Deserialize)]
struct Cases {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Counts {
    objective: usize,
}

#[derive(Deserialize)]
struct Case {
    objectives: Vec<Vec<f64>>,
    aspiration_points: Vec<Vec<f64>>,
    epsilon: f64,
    counts: Option<Counts>,
    preference_ranks: Option<Vec<usize>>,
    cleared: Option<Vec<bool>>,
    population_objectives: Option<Vec<Vec<f64>>>,
    error: Option<String>,
}

/// Return a fixture with four parents, a prescribed objective batch, and one generation.
fn options(points: Array2<f64>, offspring: usize) -> ParetoSearchOptions {
    ParetoSearchOptions {
        survival: ParetoSurvival::ReferencePoints,
        aspiration_points: Some(points),
        population_size: 4,
        offspring_size: Some(offspring),
        max_iterations: 1,
        ..Default::default()
    }
}

#[test]
/// Both native solvers preserve the reference order, including exact ties and distant targets.
fn preference_matches_designoptpy() {
    let vectors: Cases = serde_json::from_str(include_str!(
        "data/reference-vectors/G073-reference-point-preference.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for case in vectors.cases {
        let points = &case.aspiration_points;
        let matrix = Array2::from_shape_fn((points.len(), points[0].len()), |(i, j)| points[i][j]);
        let mut settings = options(matrix, case.objectives.len() - 4);
        settings.epsilon = Some(case.epsilon);
        for domain in [false, true] {
            let mut rng = ChaCha8Rng::seed_from_u64(7);
            let mut rows = case.objectives.iter();
            let mut objective = |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
                Ok(Array1::from(rows.next().unwrap().clone()))
            };
            let result = if domain {
                let mut problem = ParetoProblem::new(&mut objective, &bounds);
                pareto_search_with_domain(
                    &mut problem,
                    None,
                    &mut rng,
                    &settings,
                    &PopulationFeasibilityOptions::default(),
                    None,
                )
                .map(|result| {
                    let record = &result.history[0];
                    let rows: Vec<_> = record
                        .population
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|r| r.objectives.as_ref().unwrap().to_vec())
                        .collect();
                    assert!(record.selection_crowding.is_none());
                    (
                        rows,
                        record.preference_ranks.clone(),
                        record.cleared.clone(),
                        result.counts.objective,
                    )
                })
            } else {
                pareto_search(&mut objective, &bounds, None, &mut rng, &settings, None).map(
                    |result| {
                        let record = &result.history[0];
                        let rows: Vec<_> = record
                            .population
                            .as_ref()
                            .unwrap()
                            .objectives
                            .iter()
                            .map(|r| r.as_ref().unwrap().to_vec())
                            .collect();
                        assert!(record.selection_crowding.is_none());
                        (
                            rows,
                            record.preference_ranks.clone(),
                            record.cleared.clone(),
                            result.counts.objective,
                        )
                    },
                )
            };
            if let Some(message) = &case.error {
                let field = if message.contains("epsilon") {
                    "epsilon"
                } else {
                    "aspiration_points"
                };
                assert!(result.unwrap_err().to_string().contains(field));
            } else {
                let (population, ranks, cleared, count) = result.unwrap();
                assert_eq!(&population, case.population_objectives.as_ref().unwrap());
                assert_eq!(ranks, case.preference_ranks);
                assert_eq!(cleared, case.cleared);
                assert_eq!(count, case.counts.as_ref().unwrap().objective);
            }
        }
    }
}

#[test]
/// Each epsilon group keeps one representative before the best cleared member fills the last place.
fn clearing_includes_the_manhattan_boundary() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut settings = options(array![[0.0, 1.0]], 1);
    settings.epsilon = Some(0.5);
    for seed in 0..8 {
        // The distances between groups are 5/8 by Manhattan distance, below 1/2 by Euclidean distance.
        let mut x = [0.0, 0.25, 0.5625, 0.6875, 1.0].into_iter();
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            let v = x.next().unwrap();
            Ok(array![v, 1.0 - v])
        };
        let result = pareto_search(
            &mut objective,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(seed),
            &settings,
            None,
        )
        .unwrap();
        let record = &result.history[0];
        assert_eq!(
            record.cleared.as_ref().unwrap(),
            &[false, false, false, true]
        );
        let x: Vec<_> = record
            .population
            .as_ref()
            .unwrap()
            .objectives
            .iter()
            .map(|r| r.as_ref().unwrap()[0])
            .collect();
        assert_eq!(x[0] + x[3], 0.25);
        assert!(x[1] == 0.5625 || x[1] == 0.6875);
        assert_eq!(x[2], 1.0);
    }
}

#[test]
/// Feasible members remain first after clearing, and infeasible objectives stay unavailable.
fn preference_respects_feasibility_and_retention() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.25], [0.75], [1.0]];
    let mut settings = options(array![[1.0, 0.0]], 1);
    settings.epsilon = Some(2.0);
    settings.crossover_rate = 0.0;
    settings.mutation_rate = 0.0;
    let feasibility = PopulationFeasibilityOptions {
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..Default::default()
    };
    for details in [true, false] {
        settings.history.algorithm_details = details;
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            assert!(x[0] <= 0.5);
            Ok(array![x[0], 1.0 - x[0]])
        };
        let mut residual =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residual,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = ParetoProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let result = pareto_search_with_domain(
            &mut problem,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &settings,
            &feasibility,
            None,
        )
        .unwrap();
        let record = &result.history[0];
        let population = record.population.as_ref().unwrap();
        let count = result.counts.objective;
        assert!((2..=3).contains(&count));
        assert_eq!(population[count].point[0], 0.75);
        assert_eq!(record.preference_ranks.is_some(), details);
        assert_eq!(record.cleared.is_some(), details);
        for (i, row) in population.iter().enumerate() {
            assert_eq!(row.physically_feasible, i < count);
            if details {
                assert_eq!(record.preference_ranks.as_ref().unwrap()[i] > 0, i < count);
                assert_eq!(record.cleared.as_ref().unwrap()[i], (1..count).contains(&i));
            }
        }
    }
}

#[test]
/// Misplaced, empty and nonfinite preference options fail before evaluation.
fn invalid_preference_options_fail_validation() {
    let mut settings = options(array![[0.0, 1.0]], 1);
    settings.survival = ParetoSurvival::Crowding;
    assert!(settings.validate().is_err());
    settings.aspiration_points = None;
    settings.epsilon = Some(0.0);
    assert!(settings.validate().is_err());
    settings.survival = ParetoSurvival::ReferencePoints;
    assert!(settings.validate().is_err());
    for points in [
        Array2::zeros((0, 2)),
        array![[0.0]],
        array![[0.0, f64::INFINITY]],
    ] {
        assert!(options(points, 1).validate().is_err());
    }
}
