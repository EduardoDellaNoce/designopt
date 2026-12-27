//! Reference-direction survival in the box and domain Pareto searches.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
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
struct Case {
    objectives: Vec<Vec<f64>>,
    reference_directions: Vec<Vec<f64>>,
    population_size: usize,
    #[serde(default)]
    by_niche: bool,
    error: Option<String>,
    population_objectives: Option<Vec<Vec<f64>>>,
    niche_selection_count: Option<usize>,
    niche_indices: Option<Vec<usize>>,
    niche_distances: Option<Vec<f64>>,
}

/// Check the winning rows and their niche assignments after normalization.
#[test]
fn reference_direction_survival_matches_designoptpy() {
    let vectors: Cases = serde_json::from_str(include_str!(
        "data/reference-vectors/G072-reference-direction-survival.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for case in vectors.cases {
        let rows = case.reference_directions;
        let options = ParetoSearchOptions {
            population_size: case.population_size,
            max_iterations: 1,
            front_tolerance: 0.0,
            survival: ParetoSurvival::ReferenceDirections,
            reference_directions: Some(Array2::from_shape_fn(
                (rows.len(), rows[0].len()),
                |(i, j)| rows[i][j],
            )),
            ..Default::default()
        };
        let mut observations = case.objectives.into_iter();
        let mut objective = |_: ArrayView1<'_, f64>| Ok(Array1::from(observations.next().unwrap()));
        let result = pareto_search(
            &mut objective,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(7),
            &options,
            None,
        );
        if let Some(message) = case.error {
            let DesignOptError::InvalidInput(error) = result.unwrap_err() else {
                panic!("expected invalid reference directions");
            };
            assert!(error.contains(&message), "{error} lacks {message}");
            continue;
        }
        let result = result.unwrap();
        assert_eq!(result.status, PopulationStop::MaxIterations);
        assert_eq!(result.counts.objective, 2 * case.population_size);
        let record = &result.history[0];
        let objectives: Vec<_> = record
            .population
            .as_ref()
            .unwrap()
            .objectives
            .iter()
            .map(|row| row.as_ref().unwrap().to_vec())
            .collect();
        let indices = record.niche_indices.as_ref().unwrap();
        let mut order: Vec<_> = (0..objectives.len()).collect();
        if case.by_niche {
            // The empty niches have distinct winners but a random visit order.
            order.sort_by_key(|&i| indices[i]);
        }
        let winners: Vec<_> = order.iter().map(|&i| objectives[i].clone()).collect();
        assert_eq!(winners, case.population_objectives.unwrap());
        assert_eq!(
            Some(record.niche_selection_count),
            case.niche_selection_count
        );
        let niches: Vec<_> = order.iter().map(|&i| indices[i]).collect();
        assert_eq!(niches, case.niche_indices.unwrap());
        let actual = record.niche_distances.as_ref().unwrap();
        let expected = case.niche_distances.unwrap();
        assert_eq!(actual.len(), expected.len());
        for (&i, b) in order.iter().zip(expected) {
            let a = actual[i];
            assert!((a - b).abs() <= 4e-15 * b, "{a} != {b}");
        }
    }
}

/// The domain solver fills each niche once and retains the last complete generation at budget.
#[test]
fn domain_lattice_preserves_coverage_and_seeded_replay_without_details() {
    let bounds = DesignBox::new(Array1::zeros(4), Array1::ones(4)).unwrap();
    let initial = Array2::eye(4);
    let mut options = ParetoSearchOptions {
        survival: ParetoSurvival::ReferenceDirections,
        population_size: 4,
        max_evaluations: Some(8),
        crossover_rate: 0.0,
        mutation_rate: 0.0,
        ..Default::default()
    };
    let run = |options: &ParetoSearchOptions| {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
        pareto_search_with_domain(
            &mut ParetoProblem::new(&mut objective, &bounds),
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(4),
            options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap()
    };
    let result = run(&options);
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 8);
    assert_eq!(result.history.len(), 1);
    let record = &result.history[0];
    assert_eq!(record.niche_selection_count, 4);
    assert_eq!(record.niche_distances.as_deref(), Some([0.0; 4].as_slice()));
    let mut indices = record.niche_indices.clone().unwrap();
    indices.sort_unstable();
    assert_eq!(indices, [0, 1, 2, 3]);
    options.history.algorithm_details = false;
    let replay = run(&options);
    assert_eq!(replay.history[0].niche_selection_count, 4);
    assert!(replay.history[0].niche_indices.is_none());
    assert!(replay.history[0].niche_distances.is_none());
    for (a, b) in result
        .final_population
        .unwrap()
        .iter()
        .zip(replay.final_population.unwrap())
    {
        assert_eq!(a.point, b.point);
    }
}

/// An infeasible split uses only the violations, even with no known objective width.
#[test]
fn infeasible_ties_skip_reference_lines() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective =
        |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> { panic!("infeasible objective") };
    let mut residual = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = pareto_search_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &ParetoSearchOptions {
            survival: ParetoSurvival::ReferenceDirections,
            population_size: 3,
            max_iterations: 1,
            ..Default::default()
        },
        &PopulationFeasibilityOptions {
            infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.counts.objective, 0);
    assert_eq!(result.history[0].niche_selection_count, 0);
    assert!(result.history[0].niche_indices.is_none());
    Ok(())
}
