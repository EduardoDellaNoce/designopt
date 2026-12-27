//! Check mixed-integer genetic operators and their projections in both population paths.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Read a nonempty matrix from a reference case.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = serde_json::from_value(value.clone()).unwrap();
    Array2::from_shape_vec((rows.len(), rows[0].len()), rows.concat()).unwrap()
}

/// Degenerate draws have exact outputs independently of the random generator.
#[test]
fn operator_reference_cases() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G074-mixed-integer-operators.json"
    ))
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for case in reference["cases"].as_array().unwrap() {
        let indices: Vec<usize> =
            serde_json::from_value(case["integer_variables"].clone()).unwrap();
        let error = case["error"] == "ValueError";
        match case["operator"].as_str().unwrap() {
            "laplace_crossover" => {
                let result = laplace_crossover(
                    matrix(&case["parent_one"]).view(),
                    matrix(&case["parent_two"]).view(),
                    &indices,
                    true,
                    &LaplaceCrossoverOptions {
                        scale: case["scale"].as_f64().unwrap(),
                        ..Default::default()
                    },
                    &mut rng,
                );
                if error {
                    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
                } else {
                    let (one, two) = result.unwrap();
                    assert_eq!(one, matrix(&case["child_one"]));
                    assert_eq!(two, matrix(&case["child_two"]));
                }
            }
            "power_mutation" => {
                let lower: Vec<f64> = serde_json::from_value(case["lower"].clone()).unwrap();
                let upper: Vec<f64> = serde_json::from_value(case["upper"].clone()).unwrap();
                let bounds = DesignBox::new(lower.into(), upper.into()).unwrap();
                let result = power_mutation(
                    matrix(&case["parents"]).view(),
                    &bounds,
                    &indices,
                    &PowerMutationOptions {
                        integer_exponent: case["integer_exponent"].as_f64().unwrap(),
                        ..Default::default()
                    },
                    &mut rng,
                );
                if error {
                    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
                } else {
                    assert_eq!(result.unwrap(), matrix(&case["children"]));
                }
            }
            _ => panic!("unexpected operator"),
        }
    }
}

/// The shared displacement uses the integer scale and preserves the parent separation.
#[test]
fn laplace_draws_and_fair_truncation() {
    let first = Array2::zeros((4096, 2));
    let second = Array2::ones(first.dim());
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let (a, b) = laplace_crossover(
        first.view(),
        second.view(),
        &[1],
        false,
        &LaplaceCrossoverOptions::default(),
        &mut rng,
    )
    .unwrap();
    assert!((&b - &a).iter().all(|d| (d - 1.0).abs() < 1e-14));
    for (column, scale) in [(0, 0.15), (1, 0.35)] {
        let values = a.column(column);
        assert!(values.mean().unwrap().abs() < 0.03);
        assert!((values.mapv(f64::abs).mean().unwrap() - scale).abs() < 0.03);
    }
    let parents = Array2::from_elem((4096, 1), -0.01);
    let children = power_mutation(
        parents.view(),
        &DesignBox::new(array![-1.], array![0.]).unwrap(),
        &[0],
        &PowerMutationOptions::default(),
        &mut rng,
    )
    .unwrap();
    assert!(children.iter().all(|&x| x == -1.0 || x == 0.0));
    assert!((children.mean().unwrap() + 0.5).abs() < 0.04);
}

/// Mixed-integer truncation occurs after both operators even when some children skip mutation.
#[test]
fn fractional_intermediate_never_reaches_an_evaluation() {
    let bounds = DesignBox::new(array![-2.2, -2.0], array![3.7, 2.0]).unwrap();
    let initial = array![[-2., -1.], [3., 1.], [-1., 0.], [2., 1.5]];
    let mut options = GeneticAlgorithmOptions {
        crossover: GeneticCrossover::Laplace(Default::default()),
        mutation: GeneticMutation::Power(Default::default()),
        population: PopulationOptions {
            population_size: 4,
            max_iterations: 3,
            population_tolerance: None,
            ..Default::default()
        },
        ..Default::default()
    };
    for rate in [0., 0.5, 1.] {
        options.mutation_rate = rate;
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls += 1;
            assert_eq!(x[0].fract(), 0.0);
            assert!((-2.0..=3.0).contains(&x[0]));
            Ok(x.dot(&x))
        };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.integer_variables = vec![0];
        let result = genetic_algorithm_with_domain(
            &mut problem,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(17),
            &options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap();
        assert_eq!(result.counts.objective, calls);
        assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
        let mut fractional = false;
        for generation in result.history {
            let Some(PopulationDetails::Genetic {
                offspring,
                candidates,
                ..
            }) = generation.details
            else {
                panic!("missing genetic details")
            };
            fractional |= offspring.column(0).iter().any(|x| x.fract() != 0.);
            assert!(candidates.column(0).iter().all(|x| x.fract() == 0.));
        }
        assert!(fractional);
    }
}

/// Turning off stage diagnostics preserves seeded trials and evaluation counts.
#[test]
fn scalar_variation_replays_without_details() {
    let bounds = DesignBox::new(array![0., 0.], array![1., 1.]).unwrap();
    let mut options = GeneticAlgorithmOptions {
        crossover: GeneticCrossover::Laplace(Default::default()),
        mutation: GeneticMutation::Power(Default::default()),
        population: PopulationOptions {
            population_size: 7,
            max_iterations: 3,
            ..Default::default()
        },
        ..Default::default()
    };
    let solve = |options: &GeneticAlgorithmOptions| {
        genetic_algorithm(
            &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(4),
            options,
            None,
        )
        .unwrap()
    };
    let result = solve(&options);
    assert!(result.history[0].details.is_some());
    options.population.history.algorithm_details = false;
    let repeated = solve(&options);
    assert!(repeated.history[0].details.is_none());
    assert_eq!(result.point, repeated.point);
    assert_eq!(result.counts, repeated.counts);
    assert_eq!(result.status, repeated.status);
}

/// Deep et al. (2009), Appendix problem 5, has minimum -68 at the integer point (2, 0, 5).
#[test]
fn quadratic_integer_problem_five() {
    let bounds = DesignBox::new(array![0., 0., 0.], array![10., 10., 10.]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        Ok(x[0].powi(2) + x[0] * x[1] + 2. * x[1].powi(2) - 6. * x[0] - 2. * x[1] - 12. * x[2])
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(
            array![
                2. * x[0].powi(2) + x[1].powi(2) - 15.,
                -x[0] + 2. * x[1] + x[2] - 3.
            ],
            array![],
        )
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(2, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0, 1, 2];
    problem.constraints = Some(&mut constraints);
    let options = GeneticAlgorithmOptions {
        crossover: GeneticCrossover::Laplace(Default::default()),
        mutation: GeneticMutation::Power(Default::default()),
        population: PopulationOptions {
            population_size: 30,
            max_iterations: 30,
            objective_threshold: Some(-68.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = genetic_algorithm_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::ObjectiveThreshold);
    assert!(result.feasible);
    assert_eq!(result.objective_value, Some(-68.0));
    assert_eq!(result.point, Some(array![2., 0., 5.]));
}
