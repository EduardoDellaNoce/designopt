//! Protect mixed-domain population methods and native extension callbacks.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[test]
/// Every remaining scalar family observes integral designs and retains a feasible original incumbent.
fn scalar_families_preserve_integer_physical_evidence_and_independent_caps() {
    for method in 0..3 {
        let bounds = DesignBox::new(array![0.0, 7.0], array![4.0, 7.0]).unwrap();
        let trace = Rc::new(RefCell::new(Vec::new()));
        let objective_trace = Rc::clone(&trace);
        let mut objective = move |x: ArrayView1<'_, f64>| -> Result<f64> {
            assert_eq!(x[0].fract(), 0.0);
            assert_eq!(x[1], 7.0);
            objective_trace.borrow_mut().push(('o', x[0]));
            Ok(x[0].powi(2))
        };
        let constraint_trace = Rc::clone(&trace);
        let mut residuals = move |x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
            assert_eq!(x[0].fract(), 0.0);
            constraint_trace.borrow_mut().push(('c', x[0]));
            ConstraintResiduals::new(array![2.0 - x[0]], array![])
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.integer_variables = vec![0];
        problem.constraints = Some(&mut constraints);
        let population = PopulationOptions {
            population_size: 4,
            max_iterations: 4,
            max_evaluations: Some(100),
            population_tolerance: None,
            ..PopulationOptions::default()
        };
        let feasibility = PopulationFeasibilityOptions {
            max_constraint_evaluations: Some(11),
            ..PopulationFeasibilityOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(312 + method);
        let initial = array![[0.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0]];
        let result = match method {
            0 => particle_swarm_with_domain(
                &mut problem,
                Some(initial.view()),
                &mut rng,
                &ParticleSwarmOptions {
                    population,
                    ..ParticleSwarmOptions::default()
                },
                &feasibility,
                None,
            ),
            1 => genetic_algorithm_with_domain(
                &mut problem,
                Some(initial.view()),
                &mut rng,
                &GeneticAlgorithmOptions {
                    population,
                    mutation_rate: 1.0,
                    ..GeneticAlgorithmOptions::default()
                },
                &feasibility,
                None,
            ),
            _ => covariance_matrix_adaptation_with_domain(
                &mut problem,
                array![2.0, 7.0].view(),
                &mut rng,
                &CovarianceMatrixAdaptationOptions {
                    population_size: Some(4),
                    max_iterations: 4,
                    point_tolerance: 0.0,
                    objective_tolerance: 0.0,
                    ..CovarianceMatrixAdaptationOptions::default()
                },
                &feasibility,
                None,
            ),
        }
        .unwrap();
        assert!(matches!(
            result.status,
            FeasiblePopulationStop::MaxConstraintEvaluations
                | FeasiblePopulationStop::MaxIterations
        ));
        assert!(!result.success);
        assert!(result.feasible);
        assert_eq!(result.point.as_ref().unwrap()[0], 2.0);
        assert_eq!(result.objective_value, Some(4.0));
        assert_eq!(result.counts.objective, result.counts.constraints);
        assert!(result.counts.constraints <= 11);
        assert!(result.best_violation.as_ref().unwrap().physically_feasible);
        let trace = trace.borrow();
        for [objective, constraint] in trace.as_chunks::<2>().0 {
            assert_eq!(constraint.0, 'c');
            assert_eq!(objective.0, 'o');
            assert_eq!(constraint.1, objective.1);
        }
    }
}

#[test]
/// Initialization fills missing rows, all four genetic stages receive exact shapes, and convergence reads prior state.
fn native_callbacks_receive_full_generation_evidence_and_project_operator_results() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        assert_eq!(x[0].fract(), 0.0);
        Ok(x[0].powi(2))
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![2.0 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    let visited = Rc::new(RefCell::new(Vec::new()));
    let sampler_visited = Rc::clone(&visited);
    let mut sampler =
        move |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
            sampler_visited.borrow_mut().push("sampling");
            assert_eq!(count, 3);
            Ok(array![[3.2], [9.0], [-1.0]])
        };
    let mut convergence = |state: &PopulationConvergenceState<'_>| -> Result<bool> {
        assert_eq!(state.iteration, 1);
        assert_eq!(state.population_previous.unwrap().len(), 4);
        assert!(state.optimum_previous.is_some());
        assert!(population_objective_range(state, 0.0)?);
        assert!(!best_objective_change(state, 0.0)?);
        Ok(true)
    };
    let mut callbacks = PopulationCallbacks {
        sampling: Some(&mut sampler),
        convergence: Some(&mut convergence),
        velocity_sampling: None,
    };
    let fitness_visited = Rc::clone(&visited);
    let mut fitness = move |values: &[Option<f64>]| -> Result<Vec<f64>> {
        fitness_visited.borrow_mut().push("fitness");
        assert_eq!(values.len(), 4);
        Ok(vec![1e308; 4])
    };
    let selection_visited = Rc::clone(&visited);
    let mut selection =
        move |weights: &[f64], count: usize, _: &mut dyn RngCore| -> Result<Vec<[usize; 2]>> {
            selection_visited.borrow_mut().push("selection");
            assert_eq!(weights.len(), 4);
            assert_eq!(count, 2);
            Ok(vec![[0, 1], [2, 3]])
        };
    let crossover_visited = Rc::clone(&visited);
    let mut crossover = move |one: ArrayView2<'_, f64>,
                              two: ArrayView2<'_, f64>,
                              a: &[f64],
                              b: &[f64],
                              _: &mut dyn RngCore|
          -> Result<(Array2<f64>, Array2<f64>)> {
        crossover_visited.borrow_mut().push("crossover");
        assert_eq!(one.dim(), (2, 1));
        assert_eq!(two.dim(), one.dim());
        assert_eq!(a, b);
        Ok((
            Array2::from_elem((2, 1), 3.0),
            Array2::from_elem((2, 1), 3.0),
        ))
    };
    let mutation_visited = Rc::clone(&visited);
    let mut mutation = move |rows: ArrayView2<'_, f64>,
                             _: &DesignBox,
                             _: &mut dyn RngCore|
          -> Result<Array2<f64>> {
        mutation_visited.borrow_mut().push("mutation");
        assert_eq!(rows.dim(), (4, 1));
        Ok(Array2::from_elem((4, 1), 2.4))
    };
    let mut operators = GeneticOperators {
        fitness: Some(&mut fitness),
        selection: Some(&mut selection),
        crossover: Some(&mut crossover),
        mutation: Some(&mut mutation),
    };
    let options = GeneticAlgorithmOptions {
        population: PopulationOptions {
            population_size: 4,
            max_iterations: 4,
            ..PopulationOptions::default()
        },
        mutation_rate: 1.0,
        ..GeneticAlgorithmOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result = genetic_algorithm_with_callbacks(
        &mut problem,
        Some(array![[4.0]].view()),
        &mut rng,
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut callbacks,
        &mut operators,
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::CustomConvergence);
    assert!(result.success);
    assert_eq!(result.counts.objective, 8);
    assert_eq!(result.point.unwrap(), array![2.0]);
    assert_eq!(
        *visited.borrow(),
        vec!["sampling", "fitness", "selection", "crossover", "mutation"]
    );
}

#[test]
/// Neither objective agreement nor a custom stop turns physically infeasible observations into success.
fn infeasible_scalar_populations_do_not_claim_convergence_success() {
    for method in 0..3 {
        let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
        let mut residuals =
            |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let population = PopulationOptions {
            population_size: 4,
            max_iterations: 2,
            ..PopulationOptions::default()
        };
        let feasibility = PopulationFeasibilityOptions::default();
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let result = match method {
            0 => particle_swarm_with_domain(
                &mut problem,
                None,
                &mut rng,
                &ParticleSwarmOptions {
                    population,
                    ..ParticleSwarmOptions::default()
                },
                &feasibility,
                None,
            ),
            1 => genetic_algorithm_with_domain(
                &mut problem,
                None,
                &mut rng,
                &GeneticAlgorithmOptions {
                    population,
                    ..GeneticAlgorithmOptions::default()
                },
                &feasibility,
                None,
            ),
            _ => covariance_matrix_adaptation_with_domain(
                &mut problem,
                array![2.0].view(),
                &mut rng,
                &CovarianceMatrixAdaptationOptions {
                    max_iterations: 2,
                    population_size: Some(4),
                    point_tolerance: 1e10,
                    ..CovarianceMatrixAdaptationOptions::default()
                },
                &feasibility,
                None,
            ),
        }
        .unwrap();
        assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
        assert_eq!(result.n_iterations, 2);
        assert!(!result.success);
        assert!(!result.feasible);
        assert!(result.population_spread_satisfied);
        assert!(result.best_feasible.is_none());
        assert_eq!(result.best_infeasible.unwrap().violation, 1.0);
    }
}

#[test]
/// Pareto archive qualification has its own residual work and never returns unverified tradeoffs as feasible.
fn mixed_pareto_archive_is_verified_within_its_separate_cap() {
    for cap in [100, 4] {
        let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            assert_eq!(x[0].fract(), 0.0);
            Ok(array![x[0], 4.0 - x[0]])
        };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 - x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = ParetoProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let options = ParetoSearchOptions {
            population_size: 4,
            max_iterations: 0,
            ..ParetoSearchOptions::default()
        };
        let feasibility = PopulationFeasibilityOptions {
            max_constraint_evaluations: Some(cap),
            ..PopulationFeasibilityOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        let result = pareto_search_with_domain(
            &mut problem,
            Some(array![[0.2], [1.2], [2.2], [3.2]].view()),
            &mut rng,
            &options,
            &feasibility,
            None,
        )
        .unwrap();
        assert_eq!(result.counts.objective, 4);
        assert!(!result.success);
        assert_eq!(result.observed_archive.len(), 3);
        assert_eq!(result.best_infeasible.unwrap().point, array![0.0]);
        if cap == 100 {
            assert_eq!(result.counts.constraints, 7);
            assert!(result.archive_verification_complete);
            assert!(result.feasible);
            assert_eq!(result.archive.len(), 3);
            assert!(
                result
                    .archive
                    .iter()
                    .all(|x| x.physically_feasible && x.objectives.is_some())
            );
        } else {
            assert_eq!(result.counts.constraints, 4);
            assert!(!result.archive_verification_complete);
            assert!(!result.qualification_available);
            assert_eq!(result.archive.len(), result.observed_archive.len());
            assert_eq!(
                result.status,
                FeasiblePopulationStop::MaxConstraintEvaluations
            );
            assert_eq!(result.solver_status, FeasiblePopulationStop::MaxIterations);
        }
    }
}

#[test]
/// An explicit continuous sweep preserves outside rows while domain labels retain actual membership.
fn direct_sampling_sweep_and_missing_row_callbacks_are_explicit() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let options = BruteForceOptions {
        max_evaluations: 4,
        objective_threshold: Some(-1.5),
        ..BruteForceOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let mut callbacks = PopulationCallbacks::default();
    let extension = DirectSamplingOptions {
        outside_points: SamplingOutsidePolicy::Sweep,
        initial_designs: None,
    };
    let result = brute_force_sampling_with_callbacks(
        &mut problem,
        Some(array![[2.0], [-1.0]].view()),
        &mut rng,
        &options,
        &PopulationFeasibilityOptions::default(),
        &extension,
        &mut callbacks,
        None,
    )
    .unwrap();
    assert!(!result.success && !result.feasible);
    assert_eq!(result.point.unwrap(), array![2.0]);
    assert!(result.best_feasible.is_none());
    assert!(
        result
            .final_population
            .as_ref()
            .unwrap()
            .iter()
            .all(|row| !row.domain_feasible && !row.physically_feasible)
    );
    assert_eq!(result.outside_points, SamplingOutsidePolicy::Sweep);
    let mut sampler = |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
        assert_eq!(count, 3);
        Ok(array![[2.0], [0.5], [-1.0]])
    };
    let mut callbacks = PopulationCallbacks {
        sampling: Some(&mut sampler),
        convergence: None,
        velocity_sampling: None,
    };
    let extension = DirectSamplingOptions {
        initial_designs: Some(array![[0.25]]),
        ..DirectSamplingOptions::default()
    };
    let result = brute_force_sampling_with_callbacks(
        &mut problem,
        None,
        &mut rng,
        &BruteForceOptions {
            max_evaluations: 4,
            ..BruteForceOptions::default()
        },
        &PopulationFeasibilityOptions::default(),
        &extension,
        &mut callbacks,
        None,
    )
    .unwrap();
    assert_eq!(result.counts.objective, 4);
    let points: Vec<_> = result
        .final_population
        .unwrap()
        .into_iter()
        .map(|x| x.point[0])
        .collect();
    assert_eq!(points, vec![0.25, 1.0, 0.5, 0.0]);
}

#[test]
/// Public genetic operators retain their numerical contracts and accept a callback's dynamic generator.
fn standalone_genetic_operators_preserve_weights_parent_pairs_and_shapes() {
    assert_eq!(
        normalized_fitness(array![-f64::MAX, f64::MAX].view(), 1.0).unwrap(),
        array![1.0, 0.0]
    );
    assert_eq!(
        inverse_fitness(array![2.0, 4.0, 1.0].view()).unwrap(),
        array![0.5, 0.25, 1.0]
    );
    let mut rng = ChaCha8Rng::seed_from_u64(95);
    let generator: &mut dyn RngCore = &mut rng;
    let pairs =
        roulette_wheel_selection(array![1e308, 0.0, 0.0].view(), Some(8), generator).unwrap();
    assert!(pairs.iter().all(|p| p[0] == 0 && p[1] != 0));
    assert!(roulette_wheel_selection(array![-1.0, 2.0].view(), None, generator).is_err());
    let one = array![[0.0, 1.0], [1.0, 0.0]];
    let two = array![[1.0, 0.0], [0.0, 1.0]];
    let (a, b) = arithmetic_crossover(one.view(), two.view(), generator).unwrap();
    for ((&a, &b), (&x, &y)) in a.iter().zip(b.iter()).zip(one.iter().zip(two.iter())) {
        assert!((a + b - x - y).abs() < 1e-15);
    }
    let (a, b) = variable_exchange_crossover(one.view(), two.view(), generator).unwrap();
    for ((&a, &b), (&x, &y)) in a.iter().zip(b.iter()).zip(one.iter().zip(two.iter())) {
        assert!((a == x && b == y) || (a == y && b == x));
    }
    let (best, _) = heuristic_crossover(
        one.view(),
        two.view(),
        array![1.0, 2.0].view(),
        array![2.0, 1.0].view(),
        generator,
    )
    .unwrap();
    assert_eq!(best, array![[1.0, 0.0], [1.0, 0.0]]);
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let middle = Array2::from_elem((3, 2), 0.5);
    let boundary = boundary_mutation(middle.view(), &bounds, generator).unwrap();
    assert!(
        boundary.rows().into_iter().all(|row| row
            .iter()
            .filter(|&&x| x == 0.0 || x == 1.0)
            .count()
            == 1)
    );
    assert_eq!(
        uniform_mutation(Array2::zeros((0, 2)).view(), &bounds, generator)
            .unwrap()
            .dim(),
        (0, 2)
    );
}

#[test]
/// Pareto rank grouping is separate from physical tolerance, and final checks can reject an earlier archive.
fn pareto_rank_ties_and_independent_rejections_retain_their_evidence() {
    for ties in [ParetoViolationTies::default(), ParetoViolationTies::Exact] {
        let bounds = DesignBox::new(array![0.0], array![3.0]).unwrap();
        let mut objective =
            |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 3.0 - x[0]]) };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 + 1e-7 * x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = ParetoProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        problem.violation_ties = ties;
        let options = ParetoSearchOptions {
            population_size: 4,
            offspring_size: Some(1),
            max_iterations: 1,
            mutation_rate: 0.0,
            crossover_rate: 0.0,
            ..ParetoSearchOptions::default()
        };
        let result = pareto_search_with_domain(
            &mut problem,
            Some(array![[0.0], [1.0], [2.0], [3.0]].view()),
            &mut ChaCha8Rng::seed_from_u64(9),
            &options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap();
        let ranks = result.history[0].selection_ranks.as_ref().unwrap();
        match ties {
            ParetoViolationTies::Exact => assert!(ranks.iter().any(|&x| x > 0)),
            _ => assert!(ranks.iter().all(|&x| x == 0)),
        }
        assert!(!result.feasible);
    }
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 1.0 - x[0]]) };
    let mut count = 0;
    let mut residuals = |_: ArrayView1<'_, f64>| {
        count += 1;
        ConstraintResiduals::new(array![if count <= 2 { -1.0 } else { 1.0 }], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = pareto_search_with_domain(
        &mut problem,
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(9),
        &ParetoSearchOptions {
            population_size: 2,
            max_iterations: 0,
            ..ParetoSearchOptions::default()
        },
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.counts.constraints, 4);
    assert!(result.archive_verification_complete);
    assert!(result.archive.is_empty());
    assert_eq!(result.observed_archive.len(), 2);
    assert_eq!(result.verification_rejections.len(), 2);
    assert!(!result.success);
    assert_eq!(result.best_infeasible.unwrap().violation, 1.0);
}

#[test]
/// Python-style summed residual excess remains a named policy without changing the existing maximum default.
fn summed_violation_is_explicit_and_preserves_original_residuals() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
    let mut residuals =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![3.0, 4.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(2, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = brute_force_sampling_with_domain(
        &mut problem,
        Some(array![[0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(9),
        &BruteForceOptions::default(),
        &PopulationFeasibilityOptions {
            violation_measure: PopulationViolationMeasure::SumExcess,
            ..PopulationFeasibilityOptions::default()
        },
        None,
    )
    .unwrap();
    let best = result.best_violation.unwrap();
    assert_eq!(best.violation, 7.0);
    assert_eq!(best.raw_violation, 4.0);
    assert_eq!(best.residuals.inequality, array![3.0, 4.0]);
    assert!(!result.feasible);
}
