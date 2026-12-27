//! Neighborhood selection, variation and evidence for decomposition evolution.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Each score uses the updated ideal and each neighbor's own weights, even during global mating.
#[test]
fn replacements_match_designoptpy() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G110-decomposition-evolution.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0.], array![1.])?;
    for case in reference["cases"].as_array().unwrap() {
        let o = &case["options"];
        let weights: Vec<[f64; 2]> = serde_json::from_value(o["weights"].clone()).unwrap();
        let mut options = DecompositionEvolutionOptions {
            weights: Some(Array2::from(weights)),
            ..Default::default()
        };
        if case["error"].is_string() {
            assert!(
                options
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("weights")
            );
            continue;
        }
        options.scalarization = serde_json::from_value(o["scalarization"].clone()).unwrap();
        options.neighborhood_size = serde_json::from_value(o["neighborhood_size"].clone()).unwrap();
        options.neighborhood_probability = o["neighborhood_probability"].as_f64().unwrap();
        options.max_evaluations = serde_json::from_value(o["max_evaluations"].clone()).unwrap();
        let initial: Vec<[f64; 1]> =
            serde_json::from_value(case["initial_design"].clone()).unwrap();
        let observations: Vec<Vec<[f64; 2]>> =
            serde_json::from_value(case["observations"].clone()).unwrap();
        let mut batches = observations.into_iter();
        let mut model = RowBatchMultiObjective::new(|x: ArrayView2<'_, f64>| {
            let rows = batches.next().unwrap();
            assert_eq!(rows.len(), x.nrows());
            Ok(Array2::from(rows))
        });
        let result = decomposition_evolution(
            &mut ParetoProblem::new(&mut model, &bounds),
            Some(Array2::from(initial).view()),
            &mut ChaCha8Rng::seed_from_u64(8),
            &options,
            None,
        )?;
        let values = |rows: &[FeasibleParetoCandidate]| {
            rows.iter()
                .map(|r| r.objectives.as_ref().unwrap().to_vec())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            serde_json::json!(values(result.final_population.as_ref().unwrap())),
            case["final_population_objectives"]
        );
        assert_eq!(
            serde_json::json!(values(&result.archive)),
            case["pareto_objectives"]
        );
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert!(result.history.is_empty());
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(
            result.counts.objective_batches,
            case["counts"]["objective_batches"]
        );
        assert_eq!(result.counts.subproblems, case["counts"]["subproblems"]);
    }
    Ok(())
}

/// Differential children read earlier replacements and the archive keeps every distinct tradeoff.
#[test]
fn differential_parents_follow_the_current_neighborhood() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![1.])?;
    let initial = Array2::from_shape_fn((6, 1), |(i, _)| (5 + i) as f64 / 16.);
    let mut model = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1. - x[0].sqrt()]);
    let options = DecompositionEvolutionOptions {
        population_size: Some(6),
        neighborhood_size: Some(3),
        neighborhood_probability: 1.0,
        variation: DecompositionVariation::Differential,
        differential_weight: Some(0.25),
        mutation_rate: Some(0.),
        max_replacements: 1,
        ..Default::default()
    };
    let result = decomposition_evolution(
        &mut ParetoProblem::new(&mut model, &bounds),
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        Some(&mut |record| record.iteration == 1),
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::Stopped);
    assert!(!result.success);
    assert_eq!(result.n_iterations, 1);
    let record = &result.history[0];
    assert_eq!(record.counts, result.counts);
    assert_eq!(
        (record.counts.objective, record.counts.subproblems),
        (12, 6)
    );
    assert!((0.0..=result.elapsed_seconds).contains(&record.elapsed_seconds));
    let mut current = initial.column(0).to_vec();
    let mut observed = current.clone();
    let parents = record.parents.as_ref().unwrap();
    let replacements = record.replacements.as_ref().unwrap();
    assert_eq!(replacements.dim(), (6, 1));
    for (i, child) in record.offspring.as_ref().unwrap().iter().enumerate() {
        let start = i.saturating_sub(1).min(3);
        let [a, b] = [parents[[i, 0]], parents[[i, 1]]];
        let mut local = [i, a, b];
        local.sort();
        assert_eq!(local, [start, start + 1, start + 2]);
        let x = current[i] + 0.25 * (current[a] - current[b]);
        assert_eq!(child.point, array![x]);
        observed.push(x);
        let j = replacements[[i, 0]];
        if j != -1 {
            assert!(local.contains(&(j as usize)));
            current[j as usize] = x;
        }
    }
    let points =
        |rows: &[FeasibleParetoCandidate]| rows.iter().map(|r| r.point[0]).collect::<Vec<_>>();
    assert_eq!(points(result.final_population.as_ref().unwrap()), current);
    let mut archive = points(&result.archive);
    archive.sort_by(f64::total_cmp);
    observed.sort_by(f64::total_cmp);
    observed.dedup();
    assert_eq!(archive, observed);
    Ok(())
}

/// Crossover uses one fraction per child. A scalar tie leaves distinct designs in the archive.
#[test]
fn crossover_and_extra_simplex_rows_preserve_ties() -> Result<()> {
    let bounds = DesignBox::new(array![0., 0.], array![1., 1.])?;
    let initial = array![[0., 1.], [0.25, 0.75], [0.5, 0.5], [1., 0.]];
    let mut model = |_: ArrayView1<'_, f64>| Ok(array![1., 1., 1.]);
    let options = DecompositionEvolutionOptions {
        population_size: Some(4),
        mutation_rate: Some(0.),
        max_iterations: 1,
        ..Default::default()
    };
    let result = decomposition_evolution(
        &mut ParetoProblem::new(&mut model, &bounds),
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(11),
        &options,
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert!(!result.success);
    let record = &result.history[0];
    let weights = record.weights.as_ref().unwrap();
    assert_eq!(weights.dim(), (4, 3));
    assert!(weights.row(3).iter().all(|&x| x > 0.0));
    assert!((weights.row(3).sum() - 1.0).abs() <= f64::EPSILON);
    let parents = record.parents.as_ref().unwrap();
    for (i, child) in record.offspring.as_ref().unwrap().iter().enumerate() {
        let a = initial[[parents[[i, 0]], 0]];
        let b = initial[[parents[[i, 1]], 0]];
        assert_ne!(a, b);
        assert!((a.min(b)..=a.max(b)).contains(&child.point[0]));
        assert!((child.point.sum() - 1.).abs() <= f64::EPSILON);
        assert!(result.archive.iter().any(|r| r.point == child.point));
    }
    assert!(
        record
            .replacements
            .as_ref()
            .unwrap()
            .iter()
            .all(|&j| j == -1)
    );
    Ok(())
}

/// A denied final check preserves the accepted residuals and the original generation stop.
#[test]
fn row_limits_preserve_integer_observations_and_qualification_evidence() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![4.])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        assert_eq!(x[0], x[0].round());
        Ok(array![x[0], -x[0]])
    };
    let mut observations = [3., 4., 0.1, 1.].into_iter();
    let mut residual = |_: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![observations.next().unwrap()], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.2)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(8) });
    let mut options = DecompositionEvolutionOptions {
        population_size: Some(2),
        max_iterations: 1,
        max_evaluations: Some(0),
        evaluation_ledger: Some(ledger.clone()),
        ..Default::default()
    };
    let initial = array![[0.], [4.]];
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let denied =
        decomposition_evolution(&mut problem, Some(initial.view()), &mut rng, &options, None)?;
    assert_eq!(denied.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!((denied.counts.total(), denied.counts.subproblems), (0, 0));
    assert!(!denied.qualification_available && denied.final_population.unwrap().is_empty());

    options.max_evaluations = Some(10);
    let result =
        decomposition_evolution(&mut problem, Some(initial.view()), &mut rng, &options, None)?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(result.solver_status, FeasiblePopulationStop::MaxIterations);
    assert!(
        !result.success && !result.qualification_available && !result.archive_verification_complete
    );
    assert_eq!(result.counts.total(), ledger.counts().total());
    assert_eq!((result.counts.objective, result.counts.constraints), (4, 4));
    assert_eq!(result.observed_archive.len(), 1);
    let accepted = &result.observed_archive[0];
    assert_eq!(result.history[0].ideal_point, accepted.objectives);
    for row in result.final_population.unwrap() {
        assert_eq!(row.point, accepted.point);
        assert_eq!(row.residuals.inequality, array![0.1]);
    }
    Ok(())
}

/// Only summed excess beyond the tolerances favors the first child over both incumbents.
#[test]
fn infeasible_children_compete_by_summed_excess() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![1.])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], -x[0]]);
    // The first incumbent has a smaller maximum excess. The second has a smaller raw sum.
    let mut observations = [(2., -2.), (0., -2.75), (0.9, -2.5), (3., 0.)].into_iter();
    let mut residual = |_: ArrayView1<'_, f64>| {
        let (g, h) = observations.next().unwrap();
        ConstraintResiduals::new(array![g], array![h])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 1, 1.)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = DecompositionEvolutionOptions {
        population_size: Some(2),
        history: PopulationHistoryOptions {
            retain: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = decomposition_evolution(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        Some(&mut |record| {
            assert_eq!(record.ideal_point, None);
            assert_eq!(record.population_violations, Some(vec![1.5, 1.5]));
            assert_eq!(record.nondominated, Some(vec![false, false]));
            true
        }),
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::Stopped);
    assert!(result.history.is_empty() && result.archive.is_empty());
    assert!(!result.success && !result.feasible);
    assert_eq!(result.counts.total(), 8);
    Ok(())
}

/// Incompatible neighborhoods and score-specific controls fail before sampling.
#[test]
fn invalid_options_name_the_field() {
    for (options, field) in [
        (
            DecompositionEvolutionOptions {
                variation: DecompositionVariation::Differential,
                neighborhood_size: Some(2),
                ..Default::default()
            },
            "neighborhood_size",
        ),
        (
            DecompositionEvolutionOptions {
                neighborhood_size: Some(3),
                max_replacements: 4,
                ..Default::default()
            },
            "max_replacements",
        ),
        (
            DecompositionEvolutionOptions {
                boundary_penalty: Some(1.),
                ..Default::default()
            },
            "boundary_penalty",
        ),
        (
            DecompositionEvolutionOptions {
                differential_weight: Some(1.),
                ..Default::default()
            },
            "differential_weight",
        ),
        (
            DecompositionEvolutionOptions {
                weights: Some(array![[f64::MAX, f64::MIN_POSITIVE], [1., 1.]]),
                ..Default::default()
            },
            "weights",
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(field));
    }
}
