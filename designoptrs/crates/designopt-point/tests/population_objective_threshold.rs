//! Protect the objective-threshold stop of differential evolution, particle swarm, and the
//! genetic algorithm (`PopulationOptions::objective_threshold`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use designopt_point::{Objective, OptimizationStatus};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Run one plain population method: differential evolution (0), particle swarm (1), or the
/// genetic algorithm (2), with the shared controls `population` and a seeded generator.
fn run_plain(
    method: usize,
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    population: PopulationOptions,
    seed: u64,
) -> Result<PopulationResult> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    match method {
        0 => differential_evolution(
            objective,
            bounds,
            None,
            &mut rng,
            &DifferentialEvolutionOptions {
                population,
                ..Default::default()
            },
            None,
        ),
        1 => particle_swarm(
            objective,
            bounds,
            None,
            &mut rng,
            &ParticleSwarmOptions {
                population,
                ..Default::default()
            },
            None,
        ),
        _ => genetic_algorithm(
            objective,
            bounds,
            None,
            &mut rng,
            &GeneticAlgorithmOptions {
                population,
                ..Default::default()
            },
            None,
        ),
    }
}

/// Return the shared controls with a population size, a generation limit, and a threshold.
fn threshold_options(size: usize, threshold: Option<f64>) -> PopulationOptions {
    PopulationOptions {
        population_size: size,
        max_iterations: 50,
        objective_threshold: threshold,
        ..Default::default()
    }
}

/// A plain run stops at the first best objective at or below the threshold.
///
/// Fixture: minimize `x0^2 + x1^2` on `[-5, 5]^2` with 8 members (seed 3) and the threshold `1.5`.
/// Each method reports `ObjectiveThreshold`, success, a best objective at or below the threshold,
/// and at least one but fewer generations than the limit (the seed misses the threshold at
/// initialization, so the generation test stops the run). Regression: the threshold is ignored,
/// or the stop is not a qualified success.
#[test]
fn population_objective_threshold_stops_the_plain_methods() {
    let bounds = DesignBox::new(array![-5.0, -5.0], array![5.0, 5.0]).unwrap();
    for method in 0..3 {
        let mut sphere = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
        let result = run_plain(
            method,
            &mut sphere,
            &bounds,
            threshold_options(8, Some(1.5)),
            3,
        )
        .unwrap();
        assert_eq!(
            result.status,
            PopulationStop::ObjectiveThreshold,
            "method {method}"
        );
        assert_eq!(result.solver_status, PopulationStop::ObjectiveThreshold);
        assert!(result.success && result.feasible, "method {method}");
        assert!(result.objective_value.unwrap() <= 1.5, "method {method}");
        // With this seed the initial population misses the threshold, so a generation test stops it.
        assert!((1..50).contains(&result.n_iterations), "method {method}");
    }
}

/// An infinite threshold stops every method after the initial population, and NaN is rejected.
///
/// `Some(+inf)` accepts the first finite best member, so `n_iterations == 0`. A NaN threshold is
/// an input error with the documented text before any objective call. Regression: the initial
/// population is not tested, or a NaN target runs the model.
#[test]
fn infinite_threshold_stops_after_initialization_and_nan_is_rejected() {
    let bounds = DesignBox::new(array![-5.0, -5.0], array![5.0, 5.0]).unwrap();
    for method in 0..3 {
        let mut sphere = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
        let result = run_plain(
            method,
            &mut sphere,
            &bounds,
            threshold_options(8, Some(f64::INFINITY)),
            1,
        )
        .unwrap();
        assert_eq!(result.status, PopulationStop::ObjectiveThreshold);
        assert_eq!(result.n_iterations, 0, "method {method}");

        let mut calls = 0_usize;
        let mut counted = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls += 1;
            Ok(x[0])
        };
        let error = run_plain(
            method,
            &mut counted,
            &bounds,
            threshold_options(8, Some(f64::NAN)),
            1,
        )
        .unwrap_err();
        assert_eq!(
            error,
            DesignOptError::InvalidInput("objective_threshold must not be NaN".into())
        );
        assert_eq!(calls, 0, "method {method}");
        let options = DifferentialEvolutionOptions {
            population: threshold_options(8, Some(f64::NAN)),
            ..Default::default()
        };
        assert!(options.validate().is_err());
    }
}

/// A domain run stops only at a physically feasible incumbent.
///
/// Fixture: minimize `x0^2 + x1^2` on `[-5, 5]^2` subject to `1 - x0 <= 0` (minimum 1 at
/// `(1, 0)`), domain differential evolution with 12 members, seed 5, and the threshold `1.5`.
/// Under feasible-first ranking the run stops with `ObjectiveThreshold`, success, and a feasible
/// design with objective at most `1.5`. Under scalar-merit ranking without merit terms, the
/// rank-first member is an infeasible member with a low objective, so the threshold never stops
/// the run. Regression: a stop at an infeasible incumbent.
#[test]
fn domain_threshold_requires_a_feasible_member() {
    let bounds = DesignBox::new(array![-5.0, -5.0], array![5.0, 5.0]).unwrap();
    for selection in [
        ConstraintSelection::FeasibleFirst,
        ConstraintSelection::ScalarMerit,
    ] {
        let mut sphere = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 - x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut sphere, &bounds);
        problem.constraints = Some(&mut constraints);
        let feasibility = PopulationFeasibilityOptions {
            constraint_selection: selection,
            ..Default::default()
        };
        let result = differential_evolution_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &DifferentialEvolutionOptions {
                population: threshold_options(12, Some(1.5)),
                ..Default::default()
            },
            &feasibility,
            None,
        )
        .unwrap();
        match selection {
            ConstraintSelection::FeasibleFirst => {
                assert_eq!(result.status, FeasiblePopulationStop::ObjectiveThreshold);
                assert_eq!(
                    result.public_status(),
                    OptimizationStatus::ObjectiveThreshold
                );
                assert!(result.success && result.feasible);
                assert!(result.objective_value.unwrap() <= 1.5);
                assert!(result.n_iterations < 50);
            }
            ConstraintSelection::ScalarMerit => {
                assert_ne!(result.status, FeasiblePopulationStop::ObjectiveThreshold);
            }
        }
    }
}
