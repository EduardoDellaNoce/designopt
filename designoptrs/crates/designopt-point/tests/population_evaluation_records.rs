//! Decomposition records of the domain population methods and Nelder-Mead.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
use designopt_point::population::*;
use designopt_point::{ObjectiveEvaluation, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Feasibility options of the fixture: scalar-merit selection, penalty constant 0.5, and the
/// record switch.
fn record_options(retain_evaluations: bool) -> PopulationFeasibilityOptions {
    let mut options = PopulationFeasibilityOptions {
        constraint_selection: ConstraintSelection::ScalarMerit,
        retain_evaluations,
        ..PopulationFeasibilityOptions::default()
    };
    options.evaluation.penalty_constant = 0.5;
    options
}

/// Run one domain method on the fixture: the sphere on `[-2, 2]^2` with the inequality
/// `x0 + x1 - 1 <= 0` (tolerance 0), three generations, and `ChaCha8Rng` seed 8. `method`
/// selects differential evolution (0), particle swarm (1), the genetic algorithm (2), or CMA-ES
/// (3, mean `[1.5, 1.5]`). Populations have six members (CMA-ES: its default size).
fn run_fixture(
    method: usize,
    feasibility: &PopulationFeasibilityOptions,
) -> FeasiblePopulationResult {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let population = PopulationOptions {
        population_size: 6,
        max_iterations: 3,
        population_tolerance: None,
        ..PopulationOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(8);
    match method {
        0 => differential_evolution_with_domain(
            &mut problem,
            None,
            &mut rng,
            &DifferentialEvolutionOptions {
                population,
                ..DifferentialEvolutionOptions::default()
            },
            feasibility,
            None,
        ),
        1 => particle_swarm_with_domain(
            &mut problem,
            None,
            &mut rng,
            &ParticleSwarmOptions {
                population,
                ..ParticleSwarmOptions::default()
            },
            feasibility,
            None,
        ),
        2 => genetic_algorithm_with_domain(
            &mut problem,
            None,
            &mut rng,
            &GeneticAlgorithmOptions {
                population,
                ..GeneticAlgorithmOptions::default()
            },
            feasibility,
            None,
        ),
        _ => covariance_matrix_adaptation_with_domain(
            &mut problem,
            array![1.5, 1.5].view(),
            &mut rng,
            &CovarianceMatrixAdaptationOptions {
                max_iterations: 3,
                ..CovarianceMatrixAdaptationOptions::default()
            },
            feasibility,
            None,
        ),
    }
    .unwrap()
}

/// Assert that a candidate's record explains its merit: the same design, the objective as the
/// base and unconstrained objective, the merit as `objective`, the observed residuals, and the
/// default squared penalty sum of those residuals. Comparisons are exact.
fn assert_record_explains(candidate: &FeasiblePopulationCandidate) {
    let record: &ObjectiveEvaluation = candidate.evaluation.as_ref().expect("a record");
    assert_eq!(record.point, candidate.point);
    assert_eq!(
        record.base_objectives,
        array![candidate.objective_value.unwrap()]
    );
    assert_eq!(
        record.unconstrained_objective,
        candidate.objective_value.unwrap()
    );
    assert_eq!(Some(record.objective), candidate.merit);
    let constraints = record.constraints.as_ref().unwrap();
    assert_eq!(constraints.inequality, candidate.residuals.inequality);
    let excess = candidate.residuals.inequality[0].max(0.0);
    assert_eq!(record.inequality_penalty, excess * excess);
}

#[test]
/// With `retain_evaluations`, every record explains its aligned value.
///
/// Fixture: `run_fixture` with scalar-merit selection and penalty constant 0.5, for the domain
/// differential evolution, particle swarm, genetic algorithm, and CMA-ES. Each population row and
/// each initial row carries the record of its merit (`assert_record_explains`); the record of each
/// generation is the record of its scalar-merit incumbent; `final_evaluation` is the record of the
/// returned point; and each differential-evolution trial record holds its trial row. Exact.
///
/// Regression: a record does not explain its aligned value, or a stage loses its records.
fn population_records_explain_each_population_value() {
    for method in 0..4 {
        let result = run_fixture(method, &record_options(true));
        for row in result.initial_population.as_ref().unwrap() {
            assert_record_explains(row);
        }
        assert_eq!(result.history.len(), 3, "method {method}");
        for record in &result.history {
            for row in record.population.as_ref().unwrap() {
                assert_record_explains(row);
            }
            let incumbent = record.best_merit.as_ref().unwrap();
            let evaluation = record.evaluation.as_ref().unwrap();
            assert_eq!(evaluation.point, incumbent.point);
            assert_eq!(Some(evaluation.objective), incumbent.merit);
            if let Some(PopulationDetails::DifferentialEvolution {
                trials,
                trial_evaluations,
                ..
            }) = &record.details
            {
                let trial_evaluations = trial_evaluations.as_ref().unwrap();
                for (row, trial) in trials.rows().into_iter().zip(trial_evaluations) {
                    assert_eq!(trial.as_ref().unwrap().point, row);
                }
            }
        }
        let final_evaluation = result.final_evaluation.as_ref().unwrap();
        assert_eq!(Some(&final_evaluation.point), result.point.as_ref());
        assert_eq!(
            Some(final_evaluation.objective),
            result.best_merit.as_ref().unwrap().merit
        );
    }
}

#[test]
/// Retaining the records changes no search result, and without the switch every record is None.
///
/// Fixture: `run_fixture` with scalar-merit selection and penalty constant 0.5, for the four domain
/// population methods, with `retain_evaluations` true and false. The point, the objective, the
/// status, the counts, and the final population designs and merits are equal exactly.
///
/// Regression: retention changes the search or its cost, or a default run keeps records.
fn retained_evaluations_change_no_search_result() {
    for method in 0..4 {
        let kept = run_fixture(method, &record_options(true));
        let plain = run_fixture(method, &record_options(false));
        assert_eq!(kept.point, plain.point, "method {method}");
        assert_eq!(kept.objective_value, plain.objective_value);
        assert_eq!(kept.status, plain.status);
        assert_eq!(kept.counts, plain.counts);
        let rows = |result: &FeasiblePopulationResult| -> Vec<(Array1<f64>, Option<f64>)> {
            result
                .final_population
                .as_ref()
                .unwrap()
                .iter()
                .map(|row| (row.point.clone(), row.merit))
                .collect()
        };
        assert_eq!(rows(&kept), rows(&plain));
        assert!(plain.final_evaluation.is_none());
        assert!(plain.history.iter().all(|record| {
            record.evaluation.is_none()
                && record
                    .population
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|row| row.evaluation.is_none())
        }));
    }
}

#[test]
/// An objective that the infeasible-objective skip did not evaluate has no record.
///
/// Fixture: feasible-first differential evolution with `InfeasibleObjectiveEvaluation::Skip` and
/// records, `f(x) = x` on `[0, 4]`, the inequality `x - 3 <= 0`, the initial rows
/// `[0.5], [1.0], [3.5], [2.0]`, and no generation. The infeasible row `[3.5]` has no record; the
/// others have one.
///
/// Regression: a skipped objective gets an invented record, or an evaluated row loses its record.
fn skipped_objectives_have_no_record() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 3.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = differential_evolution_with_domain(
        &mut problem,
        Some(array![[0.5], [1.0], [3.5], [2.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 4,
                max_iterations: 0,
                ..PopulationOptions::default()
            },
            ..DifferentialEvolutionOptions::default()
        },
        &PopulationFeasibilityOptions {
            infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
            retain_evaluations: true,
            ..PopulationFeasibilityOptions::default()
        },
        None,
    )
    .unwrap();
    let records: Vec<bool> = result
        .initial_population
        .unwrap()
        .iter()
        .map(|row| row.evaluation.is_some())
        .collect();
    assert_eq!(records, [true, true, false, true]);
}

#[test]
/// Direct sampling and Pareto search keep no decomposition records, so `retain_evaluations` is
/// an input error before any callback there.
///
/// Regression: an option without effect is accepted.
fn retain_evaluations_is_rejected_by_sampling_and_pareto() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = Cell::new(0usize);
    let message = "retain_evaluations is supported by differential evolution, particle swarm, the genetic algorithm, and CMA-ES";
    let options = PopulationFeasibilityOptions {
        retain_evaluations: true,
        ..PopulationFeasibilityOptions::default()
    };
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0])
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let sampling = brute_force_sampling_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &BruteForceOptions {
            max_evaluations: 4,
            ..BruteForceOptions::default()
        },
        &options,
        None,
    );
    assert!(matches!(&sampling, Err(DesignOptError::InvalidInput(m)) if m == message));
    let mut vector = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls.set(calls.get() + 1);
        Ok(array![x[0], 1.0 - x[0]])
    };
    let mut pareto = ParetoProblem::new(&mut vector, &bounds);
    let pareto_result = pareto_search_with_domain(
        &mut pareto,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &ParetoSearchOptions {
            population_size: 4,
            max_iterations: 1,
            ..ParetoSearchOptions::default()
        },
        &options,
        None,
    );
    assert!(matches!(&pareto_result, Err(DesignOptError::InvalidInput(m)) if m == message));
    assert_eq!(calls.get(), 0);
}

#[test]
/// Nelder-Mead trial and iteration records align with the trials and the best vertex.
///
/// Fixture: `(x0 - 0.3)^2 + 2 * (x1 - 1)^2` on `[0, 1] x [0, 4]` from `[0.25, 3.0]`, the inequality
/// `x0 + x1 - 3 <= 0`, which the start violates, five updates, and `retain_evaluations`. Each trial
/// record holds the trial design and its value; each update record holds the record of its best
/// vertex; a violated design has the default penalty `max(c, 0)^2`. Comparisons are exact.
/// Without the switch, no record is kept.
///
/// Regression: a record does not explain its trial, or a record lacks the default penalty sum.
fn nelder_mead_trial_records_align_with_trials() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 4.0])?;
    for retain_evaluations in [true, false] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            Ok((x[0] - 0.3).powi(2) + 2.0 * (x[1] - 1.0).powi(2))
        };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 3.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
        let result = nelder_mead(
            &mut objective,
            array![0.25, 3.0].view(),
            &bounds,
            Some(&mut constraints),
            &NelderMeadOptions {
                max_iterations: 5,
                retain_evaluations,
                ..NelderMeadOptions::default()
            },
            None,
        )?;
        assert_eq!(result.history.len(), 5);
        let mut violated = 0;
        for record in &result.history {
            assert_eq!(record.evaluation.is_some(), retain_evaluations);
            if let Some(evaluation) = &record.evaluation {
                assert_eq!(evaluation.point, record.point);
                assert_eq!(evaluation.objective, record.objective_value);
            }
            for trial in &record.trial_evaluations {
                let Some(evaluation) = &trial.evaluation else {
                    assert!(!retain_evaluations);
                    continue;
                };
                assert_eq!(evaluation.point, trial.point);
                assert_eq!(evaluation.objective, trial.objective_value);
                let c = evaluation.constraints.as_ref().unwrap().inequality[0];
                assert_eq!(c, trial.point[0] + trial.point[1] - 3.0);
                assert_eq!(evaluation.inequality_penalty, c.max(0.0).powi(2));
                violated += usize::from(c > 0.0);
            }
        }
        if retain_evaluations {
            assert!(violated > 0, "the fixture evaluates a violated trial");
        }
    }
    Ok(())
}
