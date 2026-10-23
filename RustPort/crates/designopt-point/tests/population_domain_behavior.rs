//! Verify physical feasibility, integer projection, independent budgets, and original-model evidence.
//!
//! Small domains have known feasible integer optima or explicit residual labels. Local seeded
//! generators make runs repeatable without prescribing a NumPy trajectory or global certificate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[test]
/// With no domain additions, native differential replay preserves the original numerical decisions.
fn additive_entry_preserves_continuous_search_and_optional_diagnostics() {
    let bounds = DesignBox::new(array![-2.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.3).powi(2)) };
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 8,
            max_iterations: 4,
            population_tolerance: None,
            retain_populations: false,
            history: PopulationHistoryOptions {
                retain: false,
                populations: false,
                algorithm_details: false,
                ..PopulationHistoryOptions::default()
            },
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let original = differential_evolution(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(17),
        &options,
        None,
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let feasibility = PopulationFeasibilityOptions {
        max_constraint_evaluations: 0,
        ..PopulationFeasibilityOptions::default()
    };
    let mut callbacks = 0;
    let mut progress = |record: &FeasiblePopulationIteration| {
        callbacks += 1;
        assert_eq!(record.iteration, callbacks);
        assert!(record.population.is_none() && record.details.is_none());
        false
    };
    let additive = differential_evolution_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(17),
        &options,
        &feasibility,
        Some(&mut progress),
    )
    .unwrap();
    assert_eq!(additive.point, original.point);
    assert_eq!(additive.objective_value, original.objective_value);
    assert_eq!(additive.counts.objective, original.evaluations);
    assert_eq!(additive.counts.constraints, 0);
    assert_eq!(additive.n_iterations, original.n_iterations);
    assert_eq!(callbacks, 4);
    assert!(
        additive.history.is_empty()
            && additive.initial_population.is_none()
            && additive.final_population.is_none()
    );
    assert_eq!(additive.status, FeasiblePopulationStop::MaxIterations);
}

#[test]
/// Both callbacks receive projected integers; feasible-first selection rejects a smaller infeasible scalar.
fn mixed_integer_differential_evolution_preserves_physical_evidence() {
    let bounds = DesignBox::new(array![-0.49, 2.0], array![4.49, 2.0]).unwrap();
    let observed = Rc::new(RefCell::new(Vec::new()));
    let objective_trace = observed.clone();
    let mut objective = move |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_trace.borrow_mut().push(('o', x.to_vec()));
        Ok(x[0].powi(2))
    };
    let constraint_trace = observed.clone();
    let mut residual = move |x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
        constraint_trace.borrow_mut().push(('c', x.to_vec()));
        ConstraintResiduals::new(array![2.0 - x[0]], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut constraints);
    let initial = array![[0.1, 2.0], [1.4, 2.0], [2.5, 2.0], [3.9, 2.0]];
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 4,
            max_iterations: 10,
            max_evaluations: 100,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        crossover_probability: 1.0,
        ..DifferentialEvolutionOptions::default()
    };
    let feasibility = PopulationFeasibilityOptions {
        max_constraint_evaluations: 17,
        ..PopulationFeasibilityOptions::default()
    };
    let result = differential_evolution_with_domain(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(result.point, Some(array![2.0, 2.0]));
    assert_eq!(result.objective_value, Some(4.0));
    assert!(result.feasible && !result.success);
    assert_eq!(
        result.status,
        FeasiblePopulationStop::MaxConstraintEvaluations
    );
    assert_eq!(result.counts.objective, 16);
    assert_eq!(result.counts.constraints, 16);
    assert_eq!(result.n_iterations, 3);
    assert_eq!(
        result.best_objective.as_ref().unwrap().objective_value,
        Some(0.0)
    );
    assert!(!result.best_objective.as_ref().unwrap().physically_feasible);
    assert_eq!(result.best_infeasible.as_ref().unwrap().point[0], 1.0);
    assert_eq!(result.best_infeasible.as_ref().unwrap().violation, 1.0);
    assert_eq!(
        result.best_feasible.as_ref().unwrap().residuals.inequality,
        array![0.0]
    );
    let trace = observed.borrow();
    assert_eq!(trace.len(), 32);
    for pair in trace.as_chunks::<2>().0 {
        assert_eq!((pair[0].0, pair[1].0), ('c', 'o'));
        assert_eq!(pair[0].1, pair[1].1);
        assert_eq!(pair[0].1[0].fract(), 0.0);
        assert_eq!(pair[0].1[1], 2.0);
        assert!((0.0..=4.0).contains(&pair[0].1[0]));
    }
}

#[test]
/// A missing callback reservation creates no partial row or fabricated feasibility.
fn objective_and_constraint_caps_are_independent_and_hard() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    for (objective_cap, constraint_cap, expected, calls) in [
        (0, 100, FeasiblePopulationStop::MaxObjectiveEvaluations, 0),
        (100, 0, FeasiblePopulationStop::MaxConstraintEvaluations, 0),
        (
            0,
            0,
            FeasiblePopulationStop::MaxObjectiveAndConstraintEvaluations,
            0,
        ),
        (11, 100, FeasiblePopulationStop::MaxObjectiveEvaluations, 8),
        (100, 11, FeasiblePopulationStop::MaxConstraintEvaluations, 8),
        (
            11,
            11,
            FeasiblePopulationStop::MaxObjectiveAndConstraintEvaluations,
            8,
        ),
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0]) };
        let mut residual =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![2.0 - x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residual,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = vec![0];
        let options = DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 4,
                max_iterations: 5,
                max_evaluations: objective_cap,
                population_tolerance: None,
                ..PopulationOptions::default()
            },
            crossover_probability: 1.0,
            ..DifferentialEvolutionOptions::default()
        };
        let feasibility = PopulationFeasibilityOptions {
            max_constraint_evaluations: constraint_cap,
            ..PopulationFeasibilityOptions::default()
        };
        let result = differential_evolution_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            &feasibility,
            None,
        )
        .unwrap();
        assert_eq!(result.status, expected);
        assert_eq!(result.counts.objective, calls);
        assert_eq!(result.counts.constraints, calls);
        assert!(!result.success);
        if calls == 0 {
            assert!(
                result.point.is_none()
                    && result.best_feasible.is_none()
                    && result.best_violation.is_none()
            );
            assert!(!result.feasible);
            assert!(result.final_population.unwrap().is_empty());
        }
    }
}

#[test]
/// An infeasible constant objective does not become physical convergence through a spread test.
fn infeasible_spread_policy_keeps_feasibility_separate() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for (policy, expected, iterations) in [
        (
            InfeasibleSpreadPolicy::ContinueSearch,
            FeasiblePopulationStop::MaxIterations,
            2,
        ),
        (
            InfeasibleSpreadPolicy::StopWithEvidence,
            FeasiblePopulationStop::PopulationSpread,
            1,
        ),
    ] {
        let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
        let mut residual =
            |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residual,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let options = DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 3,
                max_iterations: 2,
                population_tolerance: Some(0.0),
                ..PopulationOptions::default()
            },
            crossover_probability: 1.0,
            ..DifferentialEvolutionOptions::default()
        };
        let feasibility = PopulationFeasibilityOptions {
            infeasible_spread: policy,
            ..PopulationFeasibilityOptions::default()
        };
        let result = differential_evolution_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            &feasibility,
            None,
        )
        .unwrap();
        assert_eq!(result.status, expected);
        assert_eq!(result.n_iterations, iterations);
        assert!(result.population_spread_satisfied);
        assert!(!result.all_physical_feasible && !result.feasible && !result.success);
        assert!(result.best_feasible.is_none());
        assert_eq!(result.best_violation.unwrap().violation, 1.0);
    }
}

#[test]
/// Sampling projects half ties before evaluation and requires physical feasibility for a threshold hit.
fn mixed_sampling_uses_feasible_thresholds_and_complete_batch_caps() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let points = array![[0.5], [1.5], [2.5], [3.5]];
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        assert_eq!(x[0].fract(), 0.0);
        Ok(x[0] * x[0])
    };
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![2.0 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    let options = BruteForceOptions {
        max_evaluations: 4,
        batch_size: Some(2),
        objective_threshold: Some(4.0),
        ..BruteForceOptions::default()
    };
    let feasibility = PopulationFeasibilityOptions::default();
    let result = brute_force_sampling_with_domain(
        &mut problem,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::ObjectiveThreshold);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.counts.constraints, 2);
    assert_eq!(result.point, Some(array![2.0]));
    assert_eq!(result.objective_value, Some(4.0));
    assert!(result.success && result.feasible);
    let observed = result.final_population.unwrap();
    assert_eq!(observed[0].point, array![0.0]);
    assert!(!observed[0].physically_feasible);
    assert_eq!(observed[1].point, array![2.0]);
    let feasibility = PopulationFeasibilityOptions {
        max_constraint_evaluations: 3,
        ..feasibility
    };
    let options = BruteForceOptions {
        objective_threshold: None,
        ..options
    };
    let capped = brute_force_sampling_with_domain(
        &mut problem,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(
        capped.status,
        FeasiblePopulationStop::MaxConstraintEvaluations
    );
    assert_eq!(capped.counts.objective, 2);
    assert_eq!(capped.counts.constraints, 2);
    assert!(!capped.success && capped.feasible);
}

#[test]
/// Empty integer intervals fail before callbacks; a singleton integer interval retains its physical label.
fn integer_domain_validation_precedes_model_work() {
    let bounds = DesignBox::new(array![0.1], array![0.9]).unwrap();
    let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> {
        panic!("invalid integer bounds must precede callback work")
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let error = brute_force_sampling_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &BruteForceOptions::default(),
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap_err();
    assert!(matches!(error, DesignOptError::InvalidInput(_)));
    let bounds = DesignBox::new(array![0.1], array![1.1]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        assert_eq!(x[0], 1.0);
        Ok(1.0)
    };
    let mut residual = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut constraints);
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 3,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let result = differential_evolution_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.status, FeasiblePopulationStop::FixedDomain);
    assert!(!result.feasible && !result.success);
    assert_eq!(result.point, Some(array![1.0]));
    assert_eq!(result.best_violation.unwrap().violation, 1.0);
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let feasibility = PopulationFeasibilityOptions {
        integer_projection: IntegerProjection::TiesAwayFromZero,
        ..PopulationFeasibilityOptions::default()
    };
    let rounded = brute_force_sampling_with_domain(
        &mut problem,
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &BruteForceOptions::default(),
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(rounded.point, Some(array![1.0]));
    assert!(rounded.feasible);
}

#[test]
/// Norm-product overflow cannot make a larger physical violation win a feasible-first comparison.
fn scaled_violation_preserves_order_when_reported_norms_overflow() {
    let bounds = DesignBox::new(array![0.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residual = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(
            if x[0] == 0.0 {
                array![1.6e308, 1.6e308]
            } else if x[0] == 1.0 {
                array![1.4e308, 1.4e308]
            } else {
                array![f64::INFINITY, 0.0]
            },
            array![],
        )
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(2, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let feasibility = PopulationFeasibilityOptions {
        violation_measure: PopulationViolationMeasure::EuclideanExcess,
        ..PopulationFeasibilityOptions::default()
    };
    let result = brute_force_sampling_with_domain(
        &mut problem,
        Some(array![[0.0], [1.0], [2.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &BruteForceOptions::default(),
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(result.point, Some(array![1.0]));
    let best = result.best_violation.unwrap();
    assert!(best.violation.is_infinite());
    assert_eq!(best.violation_scale, 1.4e308);
    assert!((best.scaled_violation - 2.0f64.sqrt()).abs() < 1e-15);
    assert!(!result.feasible && !result.success);
}

#[test]
/// Physical tolerances preserve original residuals, and model failures remain callback errors under Reject.
fn physical_tolerances_and_callback_failures_keep_their_meaning() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> { Ok(f64::NAN) };
    let mut residual = |_x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![f64::NEG_INFINITY, 0.1], array![-0.05])
    };
    let tolerances = ConstraintTolerances::new(array![0.0, 0.2], array![0.1]).unwrap();
    let mut constraints = NonlinearConstraints::new(&mut residual, tolerances).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = BruteForceOptions {
        invalid_objective: InvalidObjectivePolicy::Reject,
        ..BruteForceOptions::default()
    };
    let result = brute_force_sampling_with_domain(
        &mut problem,
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    assert!(result.feasible && !result.success);
    assert_eq!(result.objective_value, None);
    assert_eq!(result.invalid_objectives, 1);
    let feasible = result.best_feasible.unwrap();
    assert_eq!(feasible.raw_violation, 0.1);
    assert_eq!(feasible.violation, 0.0);
    assert_eq!(
        feasible.residuals.inequality,
        array![f64::NEG_INFINITY, 0.1]
    );
    let expected = DesignOptError::Evaluation("physical work cap".into());
    let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> {
        panic!("a failing constraint callback must propagate before the objective")
    };
    let mut residual =
        |_x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> { Err(expected.clone()) };
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let error = brute_force_sampling_with_domain(
        &mut problem,
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap_err();
    assert_eq!(error, expected);
}
