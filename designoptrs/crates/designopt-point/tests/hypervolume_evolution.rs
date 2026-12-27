//! Check steady-state selection and the evidence retained at each stop.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::benchmarks::{pareto_reference_front, zdt};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    observations: Vec<Vec<f64>>,
    reference: Vec<f64>,
    candidate_indices: Vec<usize>,
    contributions: Vec<f64>,
    removed_index: usize,
    survivors: Vec<Vec<f64>>,
    archive: Vec<Vec<f64>>,
}

/// Read the observed objective rows in population order.
fn objectives(rows: &[FeasibleParetoCandidate]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.objectives.as_ref().unwrap().to_vec())
        .collect()
}

/// Including a better front would hide the three distinct exclusive areas.
#[test]
fn worst_front_areas_match_designoptpy() -> Result<()> {
    let case: Reference = serde_json::from_str(include_str!(
        "data/reference-vectors/G109-hypervolume-evolution.json"
    ))
    .unwrap();
    let mut observations = case.observations.into_iter();
    let mut objective = |_: ArrayView1<'_, f64>| Ok(Array1::from(observations.next().unwrap()));
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let options = HypervolumeEvolutionOptions {
        population_size: 3,
        max_iterations: 1,
        hypervolume_reference_point: Some(case.reference.into()),
        ..Default::default()
    };
    let result = hypervolume_evolution(
        &mut ParetoProblem::new(&mut objective, &bounds),
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        None,
    )?;
    let step = &result.history[0];
    assert_eq!(
        step.candidate_indices.as_ref().unwrap(),
        &case.candidate_indices
    );
    assert_eq!(
        step.contributions.as_ref().unwrap().to_vec(),
        case.contributions
    );
    assert_eq!(step.reference_point, options.hypervolume_reference_point);
    assert_eq!(step.removed_index, case.removed_index);
    assert_eq!(
        objectives(result.final_population.as_ref().unwrap()),
        case.survivors
    );
    assert_eq!(objectives(&result.archive), case.archive);
    Ok(())
}

/// Preserve both extremes on the Zitzler-Deb-Thiele front through single-child updates.
#[test]
fn zdt1_extremes_survive() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 0.0])?;
    let mut objective = RowBatchMultiObjective::new(|x: ndarray::ArrayView2<'_, f64>| zdt(x, 1));
    let options = HypervolumeEvolutionOptions {
        population_size: 6,
        max_iterations: 12,
        ..Default::default()
    };
    let result = hypervolume_evolution(
        &mut ParetoProblem::new(&mut objective, &bounds),
        Some(array![[0.0, 0.0], [1.0, 0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 18);
    assert_eq!(result.counts.objective_batches, 13);
    for step in &result.history {
        let archive = step.archive.as_ref().unwrap();
        for end in [0.0, 1.0] {
            assert!(archive.iter().any(|row| row.point[0] == end));
        }
        let child = step.offspring.as_ref().unwrap();
        assert_eq!(child.point[1], 0.0);
        let reference =
            pareto_reference_front("ZDT1", array![child.point[0]].view().insert_axis(Axis(0)))?;
        assert_eq!(child.objectives.as_ref().unwrap(), &reference.row(0));
    }
    Ok(())
}

/// A denied final check must not replace the survivors' original observations.
#[test]
fn denied_verification_preserves_observations() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], -x[0]]);
    // The first sum exceeds the second by 0.000001. Only exact ties share deletion priority.
    let mut observations =
        [array![2.625001, 2.625], array![5.0, 0.0], array![0.1, 0.0]].into_iter();
    let mut residuals =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(observations.next().unwrap(), array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(2, 0, 0.25)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    let options = HypervolumeEvolutionOptions {
        population_size: 2,
        max_iterations: 1,
        max_evaluations: Some(6),
        ..Default::default()
    };
    let result = hypervolume_evolution(
        &mut problem,
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(result.solver_status, FeasiblePopulationStop::MaxIterations);
    assert!(result.budget_exhausted());
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.counts.constraints, 3);
    assert!(
        !result.qualification_available && !result.archive_verification_complete && !result.success
    );
    let population = result.final_population.unwrap();
    assert!(population.iter().all(|row| row.point[0].fract() == 0.0));
    assert_eq!(population[0].residuals.inequality, array![5.0, 0.0]);
    assert_eq!(population[1].residuals.inequality, array![0.1, 0.0]);
    let step = &result.history[0];
    assert!(matches!(result.violation_ties, ParetoViolationTies::Exact));
    assert_eq!(step.removed_index, 0);
    assert_eq!(step.population_violations.as_ref().unwrap(), &[4.75, 0.0]);
    assert_eq!(step.nondominated.as_ref().unwrap(), &[false, true]);
    Ok(())
}

/// Admit whole initial batches and retain exactly the completed deletions.
#[test]
fn callback_caps_bound_all_rows() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for (cap, rows, generations) in [(0, 0, 0), (3, 0, 0), (4, 4, 0), (5, 5, 1)] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(array![x[0], -x[0]])
        };
        let options = HypervolumeEvolutionOptions {
            population_size: 4,
            max_evaluations: Some(cap),
            ..Default::default()
        };
        let result = hypervolume_evolution(
            &mut ParetoProblem::new(&mut objective, &bounds),
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &options,
            None,
        )?;
        assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
        assert_eq!(calls, rows);
        assert_eq!(result.counts.objective, calls);
        assert_eq!(result.n_iterations, generations);
        assert_eq!(result.qualification_available, rows > 0);
    }
    Ok(())
}

/// Replayed sampling draws give the same deletions. History thinning keeps progress intact.
#[test]
fn sampled_selection_replays_before_history_thinning() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0], x[0].powi(2), (1.0 - x[0]).powi(2)]);
    let options = HypervolumeEvolutionOptions {
        population_size: 5,
        monte_carlo_samples: Some(2000),
        history: PopulationHistoryOptions {
            stride: 3,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut runs = Vec::new();
    for _ in 0..2 {
        let mut observed = Vec::new();
        let result = hypervolume_evolution(
            &mut ParetoProblem::new(&mut objective, &bounds),
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &options,
            Some(&mut |record| {
                assert_eq!(record.counts.objective, 5 + record.iteration);
                observed.push((record.contributions.clone().unwrap(), record.removed_index));
                record.iteration == 4
            }),
        )?;
        assert_eq!(result.status, FeasiblePopulationStop::Stopped);
        assert_eq!(observed.len(), 4);
        assert_eq!(
            result
                .history
                .iter()
                .map(|step| step.iteration)
                .collect::<Vec<_>>(),
            [1, 3, 4]
        );
        runs.push(observed);
    }
    assert_eq!(runs[0], runs[1]);
    Ok(())
}

/// Unrepresentable exclusive areas cannot justify removing any member.
#[test]
fn unavailable_contributions_keep_the_previous_population() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![1e200 * x[0], 1e200 * (1.0 - x[0])]);
    let options = HypervolumeEvolutionOptions {
        population_size: 3,
        max_iterations: 1,
        hypervolume_reference_point: Some(array![2e200, 2e200]),
        ..Default::default()
    };
    let result = hypervolume_evolution(
        &mut ParetoProblem::new(&mut objective, &bounds),
        Some(array![[0.0], [0.5], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::NumericalError);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(
        objectives(&result.initial_population.unwrap()),
        objectives(&result.final_population.unwrap())
    );
    Ok(())
}

/// An empty sample cannot rank contributions.
#[test]
fn sampling_requires_a_positive_count() {
    let options = HypervolumeEvolutionOptions {
        monte_carlo_samples: Some(0),
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("monte_carlo_samples")
    );
}
