//! Check fitted geometry, survivor scores and finite feasible ranking in Pareto search.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

#[derive(Deserialize)]
struct Vectors {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    objectives: Vec<Vec<f64>>,
    geometry_exponent: Option<serde_json::Value>,
    survival_scores: Option<Vec<f64>>,
    population_objectives: Option<Vec<Vec<f64>>>,
    counts: Option<Counts>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Counts {
    objective: usize,
}

fn options() -> ParetoSearchOptions {
    ParetoSearchOptions {
        survival: ParetoSurvival::AdaptiveGeometry,
        population_size: 4,
        offspring_size: Some(1),
        max_iterations: 1,
        front_tolerance: 0.0,
        ..Default::default()
    }
}

/// Both search paths match the reference front fits, scores, survivor order and range error.
#[test]
fn adaptive_geometry_matches_designoptpy() {
    let vectors: Vectors = serde_json::from_str(include_str!(
        "data/reference-vectors/G107-adaptive-geometry.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for case in vectors.cases {
        for domain in [false, true] {
            let mut rng = ChaCha8Rng::seed_from_u64(7);
            let mut rows = case.objectives.iter();
            let mut objective = |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
                Ok(Array1::from(rows.next().unwrap().clone()))
            };
            let result = if domain {
                pareto_search_with_domain(
                    &mut ParetoProblem::new(&mut objective, &bounds),
                    None,
                    &mut rng,
                    &options(),
                    &PopulationFeasibilityOptions::default(),
                    None,
                )
                .map(|result| {
                    let record = &result.history[0];
                    let population: Vec<_> = record
                        .population
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|r| r.objectives.as_ref().unwrap().to_vec())
                        .collect();
                    assert!(record.selection_crowding.is_none());
                    (
                        population,
                        record.geometry_exponent,
                        record.survival_scores.clone(),
                        result.counts.objective,
                    )
                })
            } else {
                pareto_search(&mut objective, &bounds, None, &mut rng, &options(), None).map(
                    |result| {
                        let record = &result.history[0];
                        let population: Vec<_> = record
                            .population
                            .as_ref()
                            .unwrap()
                            .objectives
                            .iter()
                            .map(|r| r.as_ref().unwrap().to_vec())
                            .collect();
                        assert!(record.selection_crowding.is_none());
                        (
                            population,
                            record.geometry_exponent,
                            record.survival_scores.clone(),
                            result.counts.objective,
                        )
                    },
                )
            };
            if let Some(message) = &case.error {
                assert!(message.contains("spans"));
                assert!(result.unwrap_err().to_string().contains("spans"));
                continue;
            }
            let (population, exponent, scores, count) = result.unwrap();
            assert_eq!(count, case.counts.as_ref().unwrap().objective);
            assert_eq!(&population, case.population_objectives.as_ref().unwrap());
            let estimate = case.geometry_exponent.as_ref().unwrap();
            if let Some(expected) = estimate.as_f64() {
                assert!((exponent.unwrap() - expected).abs() <= 1e-12 * expected);
            } else {
                assert_eq!(estimate["state"], "unavailable");
                assert!(exponent.is_none());
            }
            let scores = scores.unwrap();
            let expected = case.survival_scores.as_ref().unwrap();
            assert_eq!(scores.len(), expected.len());
            for (&actual, &reference) in scores.iter().zip(expected) {
                if reference == f64::MAX {
                    assert_eq!(actual, reference);
                } else {
                    assert!((actual - reference).abs() <= 1e-12 * reference);
                }
            }
        }
    }
}

/// Skipped infeasible rows keep violation scores even when all feasible objectives coincide.
#[test]
fn skipped_rows_keep_their_constraint_observations() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.25], [0.75], [1.0]];
    let feasibility = PopulationFeasibilityOptions {
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..Default::default()
    };
    let mut settings = options();
    settings.crossover_rate = 0.0;
    settings.mutation_rate = 0.0;
    for details in [true, false] {
        settings.history.algorithm_details = details;
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            assert!(x[0] <= 0.5);
            Ok(array![0.0, 0.0])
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
        assert!(record.geometry_exponent.is_none());
        assert_eq!(record.survival_scores.is_some(), details);
        assert!(record.selection_crowding.is_none());
        let population = record.population.as_ref().unwrap();
        let count = result.counts.objective;
        assert!((2..=3).contains(&count));
        assert_eq!(population[count].point[0], 0.75);
        for (i, row) in population.iter().enumerate() {
            assert_eq!(row.objective_skipped, i >= count);
            assert_eq!(row.residuals.inequality[0], row.point[0] - 0.5);
            if let Some(scores) = &record.survival_scores {
                let expected = if row.physically_feasible {
                    f64::MAX
                } else {
                    -row.violation
                };
                assert_eq!(scores[i], expected);
            }
        }
    }
}

/// A zero cap skips every call and an exact cap preserves the last completed generation.
#[test]
fn evaluation_caps_do_not_report_success() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for cap in [0, 5] {
        let settings = ParetoSearchOptions {
            max_evaluations: Some(cap),
            max_iterations: 2,
            ..options()
        };
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            calls += 1;
            Ok(array![x[0], 1.0 - x[0]])
        };
        let result = pareto_search(
            &mut objective,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(1),
            &settings,
            None,
        )
        .unwrap();
        assert_eq!(calls, cap);
        assert_eq!(result.counts.objective, cap);
        assert_eq!(result.status, PopulationStop::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.history.len(), usize::from(cap == 5));
    }
}

/// Adaptive geometry rejects unrelated reference controls and has one canonical spelling.
#[test]
fn geometry_uses_no_reference_data() {
    let rule = ParetoSurvival::AdaptiveGeometry;
    assert_eq!(rule.as_str(), "adaptive-geometry");
    assert_eq!(ParetoSurvival::from_name(rule.as_str()), Some(rule));
    let mut settings = options();
    settings.reference_directions = Some(array![[1.0, 0.0]]);
    assert!(settings.validate().is_err());
    settings.reference_directions = None;
    settings.aspiration_points = Some(array![[0.0, 0.0]]);
    assert!(settings.validate().is_err());
    settings.aspiration_points = None;
    settings.epsilon = Some(0.0);
    assert!(settings.validate().is_err());
}
