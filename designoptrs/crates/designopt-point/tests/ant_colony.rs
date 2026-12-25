//! Gaussian sampling, archive selection and budget evidence in continuous ant colony search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::RowBatchObjective;
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::benchmarks::branin;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
    RowBatchConstraints,
};
use designopt_point::merit::{EvaluationOptions, logarithmic_barrier};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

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
        let result = ant_colony(
            &mut problem,
            Some(array![[0.0]].view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &AntColonyOptions {
                max_iterations: 1,
                ..Default::default()
            },
            &Default::default(),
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

/// Deterministic short archives, collapsed kernels and fixed sweeps match DesignOptPy.
#[test]
fn archive_cases_match_designoptpy() {
    let reference: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G106-ant-colony.json")).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let p = &case["problem"];
        let bounds = DesignBox::new(
            array![p["lower"][0].as_f64().unwrap()],
            array![p["upper"][0].as_f64().unwrap()],
        )
        .unwrap();
        let initial: Vec<[f64; 1]> = serde_json::from_value(p["initial_design"].clone()).unwrap();
        let initial = Array2::from(initial);
        let mut sphere = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x.dot(&x)) };
        let o = &case["options"];
        let options = AntColonyOptions {
            archive_size: serde_json::from_value(o["archive_size"].clone()).unwrap(),
            ants: serde_json::from_value(o["ants"].clone()).unwrap(),
            q: o["q"].as_f64().unwrap(),
            max_evaluations: serde_json::from_value(o["max_evaluations"].clone()).unwrap(),
            ..Default::default()
        };
        let result = ant_colony(
            &mut PopulationProblem::new(&mut sphere, &bounds),
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            &Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        let final_rows = result.final_population.unwrap();
        let expected = case["final_population"].as_array().unwrap();
        assert_eq!(final_rows.len(), expected.len());
        for (row, want) in final_rows.iter().zip(expected) {
            assert_eq!(row.point[0], want[0]);
        }
        if case["rank_probabilities"].is_array() {
            let Some(PopulationDetails::AntColony(info)) = &result.history[0].details else {
                panic!("missing kernel evidence")
            };
            for (i, p) in info.rank_probabilities.iter().enumerate() {
                assert!((*p - case["rank_probabilities"][i].as_f64().unwrap()).abs() < 1e-14);
            }
            for ((i, j), &sigma) in info.standard_deviations.indexed_iter() {
                assert_eq!(sigma, case["standard_deviations"][i][j]);
            }
        }
    }
}

/// A seeded search reaches a Branin minimum without claiming convergence.
#[test]
fn branin_budget_does_not_certify_the_minimum() {
    let bounds = DesignBox::new(array![-5., 0.], array![10., 15.]).unwrap();
    let mut objective = RowBatchObjective::new(branin);
    let mut search = || {
        ant_colony(
            &mut PopulationProblem::new(&mut objective, &bounds),
            Some(array![[0., 0.]].view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &AntColonyOptions::default(),
            &Default::default(),
            None,
        )
        .unwrap()
    };
    let result = search();
    assert_eq!(result.point, search().point);
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert!(!result.success);
    assert!((result.objective_value.unwrap() - 5.0 / (4.0 * std::f64::consts::PI)).abs() < 1e-6);
}

/// Each ant uses a single center and excludes it from both projected mean distances.
#[test]
fn recorded_radii_match_the_archive() {
    let bounds = DesignBox::new(array![0., 4., 0.], array![1., 4., 8.]).unwrap();
    let initial = array![[1., 4., 8.], [0., 4., 1.], [1., 4., 6.]];
    for rotate in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x.dot(&x)) };
        let options = AntColonyOptions {
            archive_size: 3,
            ants: 5,
            xi: 3.,
            rotate,
            ..Default::default()
        };
        let mut progress = |record: &FeasiblePopulationIteration| record.iteration == 1;
        let result = ant_colony(
            &mut PopulationProblem::new(&mut objective, &bounds),
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(3),
            &options,
            &Default::default(),
            Some(&mut progress),
        )
        .unwrap();
        assert_eq!(result.status, FeasiblePopulationStop::Stopped);
        let Some(PopulationDetails::AntColony(info)) = &result.history[0].details else {
            panic!("missing kernel evidence")
        };
        assert_eq!(info.directions.is_some(), rotate);
        assert!(
            bounds
                .contains(info.trials.view())
                .unwrap()
                .iter()
                .all(|&ok| ok)
        );
        let axes = Array2::<f64>::eye(2);
        for (ant, &center) in info.center_indices.iter().enumerate() {
            let basis = info.directions.as_ref().map_or(&axes, |m| &m[ant]);
            assert!(
                (basis.dot(&basis.t()) - &axes)
                    .iter()
                    .all(|x| x.abs() < 1e-12)
            );
            let start = info.starting_population.row(center);
            for (j, axis) in basis.rows().into_iter().enumerate() {
                let sum: f64 = info
                    .starting_population
                    .rows()
                    .into_iter()
                    .map(|x| (axis[0] * (x[0] - start[0]) + axis[1] * (x[2] - start[2]) / 8.).abs())
                    .sum();
                assert!((info.standard_deviations[[ant, j]] - options.xi * sum / 2.).abs() < 1e-12);
            }
        }
    }
}

/// A partial last batch cannot replace the earlier witness of a tied observation.
#[test]
fn shared_budget_preserves_the_accepted_residual() {
    let bounds = DesignBox::new(array![-1e16], array![1e16]).unwrap();
    let mut batches = Vec::new();
    let mut objective = RowBatchObjective::new(|x: ArrayView2<'_, f64>| {
        assert!(x.iter().all(|&v| v == 0.5));
        Ok(Array1::from_elem(x.nrows(), 0.25))
    });
    let mut residual = RowBatchConstraints::new(|x: ArrayView2<'_, f64>| {
        let value = [1., -0.2, -0.1][batches.len()];
        batches.push(x.nrows());
        Ok(vec![
            ConstraintResiduals::new(array![value], array![])?;
            x.nrows()
        ])
    });
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = AntColonyOptions {
        archive_size: 2,
        ants: 2,
        evaluation_ledger: Some(EvaluationLedger::new(EvaluationBudget { total: Some(11) })),
        ..Default::default()
    };
    let feasibility = PopulationFeasibilityOptions {
        retain_evaluations: true,
        ..Default::default()
    };
    let result = ant_colony(
        &mut problem,
        Some(array![[0.5], [0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(batches, [2, 2, 1]);
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert!(result.feasible && !result.success);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.counts.constraints, 5);
    assert_eq!(
        result
            .final_evaluation
            .unwrap()
            .constraints
            .unwrap()
            .inequality,
        array![-0.2]
    );
}

/// A fixed sweep finishes below its cap only when the merit is available.
#[test]
fn fixed_sweep_with_a_remaining_row() {
    let bounds = DesignBox::new(array![0.], array![0.]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut search = |evaluation| {
        ant_colony(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(4),
            &AntColonyOptions {
                max_evaluations: 3,
                ..Default::default()
            },
            &PopulationFeasibilityOptions {
                constraint_selection: ConstraintSelection::ScalarMerit,
                evaluation,
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let complete = search(EvaluationOptions::default());
    assert_eq!(complete.counts.total(), 2);
    assert_eq!(complete.status, FeasiblePopulationStop::SamplesExhausted);
    let rejected = search(EvaluationOptions {
        penalty_constant: 1.,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    });
    assert_eq!(rejected.status, FeasiblePopulationStop::NoFiniteCandidate);
    assert!(rejected.feasible && !rejected.success);
}

/// Input validation and a zero row budget precede the first objective query.
#[test]
fn invalid_scales_and_denied_start() {
    for options in [
        AntColonyOptions {
            archive_size: 1,
            ..Default::default()
        },
        AntColonyOptions {
            q: 0.,
            ..Default::default()
        },
        AntColonyOptions {
            xi: f64::INFINITY,
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
    }
    let bounds = DesignBox::new(array![0.], array![1.]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("denied objective") };
    let result = ant_colony(
        &mut PopulationProblem::new(&mut objective, &bounds),
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &AntColonyOptions {
            max_evaluations: 0,
            ..Default::default()
        },
        &Default::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert!(result.objective_value.is_none() && !result.qualification_available);
    assert_eq!(result.counts.total(), 0);
}
