//! Constraint selection of the domain population methods.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::OptimizationStatus;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::merit::{Scalarizer, logarithmic_barrier};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Run one domain population method on a problem.
///
/// Inputs: `method` selects differential evolution (0), particle swarm (1), the genetic
/// algorithm (2), or CMA-ES (3, started at `cma_mean`); `initial` holds optional initial rows;
/// `population` holds the shared controls (CMA-ES reads only its iteration limit and, when
/// `cma_size` is Some, its population size); `rng` is the caller-owned generator.
/// Output: the domain result.
#[allow(clippy::too_many_arguments)]
fn run_method(
    method: usize,
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<&Array2<f64>>,
    cma_mean: ArrayView1<'_, f64>,
    cma_size: Option<usize>,
    population: PopulationOptions,
    feasibility: &PopulationFeasibilityOptions,
    rng: &mut ChaCha8Rng,
) -> Result<FeasiblePopulationResult> {
    let initial = initial.map(|rows| rows.view());
    match method {
        0 => differential_evolution_with_domain(
            problem,
            initial,
            rng,
            &DifferentialEvolutionOptions {
                population,
                ..DifferentialEvolutionOptions::default()
            },
            feasibility,
            None,
        ),
        1 => particle_swarm_with_domain(
            problem,
            initial,
            rng,
            &ParticleSwarmOptions {
                population,
                ..ParticleSwarmOptions::default()
            },
            feasibility,
            None,
        ),
        2 => genetic_algorithm_with_domain(
            problem,
            initial,
            rng,
            &GeneticAlgorithmOptions {
                population,
                ..GeneticAlgorithmOptions::default()
            },
            feasibility,
            None,
        ),
        _ => covariance_matrix_adaptation_with_domain(
            problem,
            cma_mean,
            rng,
            &CovarianceMatrixAdaptationOptions {
                max_iterations: population.max_iterations,
                population_size: cma_size,
                ..CovarianceMatrixAdaptationOptions::default()
            },
            feasibility,
            None,
        ),
    }
}

/// Return feasibility options with the selected constraint selection and other defaults.
fn selection_options(selection: ConstraintSelection) -> PopulationFeasibilityOptions {
    PopulationFeasibilityOptions {
        constraint_selection: selection,
        ..PopulationFeasibilityOptions::default()
    }
}

#[test]
/// Without constraints, both selection modes rank by the same scalar, so every method gives the
/// same run: point, objective, counts, iteration count, and status.
///
/// Regression: the mode changes a run that has no constraint.
fn scalar_merit_and_feasible_first_agree_without_constraints() {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    for method in 0..4 {
        let mut results = Vec::new();
        for selection in [
            ConstraintSelection::FeasibleFirst,
            ConstraintSelection::ScalarMerit,
        ] {
            let mut objective =
                |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0].powi(2) + x[1].powi(2)) };
            let mut problem = PopulationProblem::new(&mut objective, &bounds);
            let population = PopulationOptions {
                population_size: 8,
                max_iterations: 5,
                ..PopulationOptions::default()
            };
            results.push(
                run_method(
                    method,
                    &mut problem,
                    None,
                    array![1.0, -1.0].view(),
                    None,
                    population,
                    &selection_options(selection),
                    &mut ChaCha8Rng::seed_from_u64(11),
                )
                .unwrap(),
            );
        }
        let (first, second) = (&results[0], &results[1]);
        assert_eq!(first.point, second.point, "method {method}");
        assert_eq!(first.objective_value, second.objective_value);
        assert_eq!(first.counts, second.counts);
        assert_eq!(first.n_iterations, second.n_iterations);
        assert_eq!(first.status, second.status);
        assert_eq!(
            first.n_iterations, 5,
            "method {method} ran every generation"
        );
    }
}

/// Read a finite number from a reference-vector JSON value.
fn number(value: &Value) -> f64 {
    value.as_f64().expect("reference vector number")
}

/// Assert relative agreement within `1e-15` of the larger magnitude.
fn assert_close(actual: f64, expected: f64) {
    let scale = actual.abs().max(expected.abs()).max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= 1e-15 * scale,
        "{actual} differs from {expected}"
    );
}

/// Read the DesignOptPy reference vector of the initial constraint selection.
fn selection_vector() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G118-population-constraint-selection.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Run differential evolution on the problem of the selection reference vector.
///
/// Inputs: the vector and the feasibility options of one case. The problem is `f(x) = x` on the
/// vector box, with the inequality `2 - x <= 0` at the vector tolerance, the four vector rows as
/// the initial population, and the vector iteration limit. Output: the result and the number of
/// objective and constraint callback calls.
fn run_selection_case(
    vector: &Value,
    feasibility: &PopulationFeasibilityOptions,
) -> (Result<FeasiblePopulationResult>, usize) {
    let inputs = &vector["inputs"];
    let lower = Array1::from_iter(inputs["lower"].as_array().unwrap().iter().map(number));
    let upper = Array1::from_iter(inputs["upper"].as_array().unwrap().iter().map(number));
    let bounds = DesignBox::new(lower, upper).unwrap();
    let rows = inputs["initial_design"].as_array().unwrap();
    let initial = Array2::from_shape_fn((rows.len(), 1), |(i, j)| number(&rows[i][j]));
    let tolerance = number(&inputs["constraint_tolerance"]);
    let calls = Cell::new(0usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0])
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        ConstraintResiduals::new(array![2.0 - x[0]], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, tolerance).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let population = PopulationOptions {
        population_size: inputs["population_size"].as_u64().unwrap() as usize,
        max_iterations: inputs["max_iterations"].as_u64().unwrap() as usize,
        ..PopulationOptions::default()
    };
    let result = run_method(
        0,
        &mut problem,
        Some(&initial),
        array![0.0].view(),
        None,
        population,
        feasibility,
        &mut ChaCha8Rng::seed_from_u64(0),
    );
    (result, calls.get())
}

/// Return the feasibility options of one case of the selection reference vector: its constraint
/// selection and, when the case has one, its `inequality_merit_weight` as the merit policy.
fn vector_case_options(case: &Value) -> PopulationFeasibilityOptions {
    let selection =
        ConstraintSelection::from_name(case["constraint_selection"].as_str().unwrap()).unwrap();
    let mut options = selection_options(selection);
    if let Some(weight) = case.get("inequality_merit_weight") {
        options.evaluation.inequality_merit_weight = array![number(weight)];
    }
    options
}

#[test]
/// The initial incumbent of differential evolution follows the selection mode: feasible-first
/// returns the best feasible design, scalar-merit the lowest merit, also when it is infeasible.
/// The cases come from the DesignOptPy reference vector. Tolerance: the point exactly, the
/// objective and the merit with relative tolerance `1e-15`, flags and status exactly.
///
/// Regression: scalar-merit still ranks feasibility first, or feasible-first returns an infeasible
/// design while a feasible one exists.
fn initial_selection_follows_the_mode() {
    let vector = selection_vector();
    let inputs = &vector["inputs"];
    for (name, selection) in [
        ("feasible-first", ConstraintSelection::FeasibleFirst),
        ("scalar-merit", ConstraintSelection::ScalarMerit),
    ] {
        assert_eq!(
            inputs["cases"][name]["constraint_selection"].as_str(),
            Some(selection.as_str())
        );
        assert_eq!(
            ConstraintSelection::from_name(selection.as_str()),
            Some(selection)
        );
        let expected = &vector["expected"][name];
        let (result, _) = run_selection_case(&vector, &selection_options(selection));
        let result = result.unwrap();
        let point = result.point.clone().unwrap();
        let expected_point: Vec<f64> = expected["point"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        assert_eq!(point.to_vec(), expected_point, "case {name}");
        assert_close(
            result.objective_value.unwrap(),
            number(&expected["objective"]),
        );
        let selected = result
            .final_population
            .as_ref()
            .unwrap()
            .iter()
            .find(|row| row.point == point)
            .unwrap();
        assert_close(selected.merit.unwrap(), number(&expected["merit"]));
        assert_eq!(result.feasible, expected["feasible"].as_bool().unwrap());
        assert_eq!(result.status.as_str(), expected["status"].as_str().unwrap());
    }
}

#[test]
/// Under scalar-merit, the merit terms of `PopulationFeasibilityOptions::evaluation` select the
/// initial incumbent: an inequality merit weight of 10 makes the feasible design at 2.5 win, and a
/// weight of 0.5 keeps the infeasible design at 0.5, whose merit is `0.5 + 0.5 * 1.5 = 1.25`.
/// `objective_value` stays the original objective. The cases come from the DesignOptPy reference
/// vector. Tolerance: the point exactly, the objective and the merit with relative tolerance
/// `1e-15`, the flag and the status exactly.
///
/// Regression: the merit terms do not reach the ranking, or `objective_value` reports the merit.
fn merit_terms_select_the_initial_design() {
    let vector = selection_vector();
    for name in ["scalar-merit-weight-10", "scalar-merit-weight-0.5"] {
        let options = vector_case_options(&vector["inputs"]["cases"][name]);
        let expected = &vector["expected"][name];
        let (result, _) = run_selection_case(&vector, &options);
        let result = result.unwrap();
        let point = result.point.clone().unwrap();
        let expected_point: Vec<f64> = expected["point"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        assert_eq!(point.to_vec(), expected_point, "case {name}");
        assert_close(
            result.objective_value.unwrap(),
            number(&expected["objective"]),
        );
        let merit = result.best_merit.as_ref().unwrap();
        assert_eq!(merit.point, point, "case {name}");
        assert_close(merit.merit.unwrap(), number(&expected["merit"]));
        assert_eq!(result.feasible, expected["feasible"].as_bool().unwrap());
        assert_eq!(result.status.as_str(), expected["status"].as_str().unwrap());
    }
}

#[test]
/// Feasible-first ranking reads no merit term, so a merit term under feasible-first is an input
/// error before any callback (reference-vector case `feasible-first-with-weight`). The message
/// names the term and suggests scalar-merit.
///
/// Regression: a merit term is silently ignored.
fn feasible_first_rejects_merit_terms() {
    let vector = selection_vector();
    let name = "feasible-first-with-weight";
    let options = vector_case_options(&vector["inputs"]["cases"][name]);
    assert_eq!(
        vector["expected"][name]["error"].as_str(),
        Some("invalid-input")
    );
    let (result, calls) = run_selection_case(&vector, &options);
    assert!(matches!(
        &result,
        Err(DesignOptError::InvalidInput(message))
            if message == "constraint_selection feasible-first does not read inequality_merit_weight; use scalar-merit or remove these terms"
    ));
    assert_eq!(calls, 0);
}

#[test]
/// A merit policy that a route cannot read is an input error before any callback. Direct
/// sampling and Pareto search rank feasible first only, so they reject a scalarizer and a merit
/// weight, and the message names both, the scalarizer first. Scalar-merit particle swarm rejects
/// a scalarizer, because its domain objective is already scalar.
///
/// Regression: a merit policy without effect is silently accepted.
fn merit_policies_without_effect_are_rejected() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let calls = Rc::new(Cell::new(0usize));
    let objective_calls = Rc::clone(&calls);
    let mut objective = move |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls.set(objective_calls.get() + 1);
        Ok(x[0])
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut policy = PopulationFeasibilityOptions::default();
    policy.evaluation.scalarizer = Some(Scalarizer::new(|rows| Ok(rows.sum_axis(Axis(1)))));
    policy.evaluation.inequality_merit_weight = array![2.0];
    let expected = "direct sampling and Pareto search do not read scalarizer, inequality_merit_weight; remove these terms";
    let sampling = brute_force_sampling_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &BruteForceOptions {
            max_evaluations: 10,
            ..BruteForceOptions::default()
        },
        &policy,
        None,
    );
    assert!(matches!(&sampling, Err(DesignOptError::InvalidInput(m)) if m == expected));
    let scalarizer = PopulationFeasibilityOptions {
        constraint_selection: ConstraintSelection::ScalarMerit,
        ..policy.clone()
    };
    let swarm = run_method(
        1,
        &mut problem,
        None,
        array![1.0].view(),
        None,
        PopulationOptions {
            population_size: 4,
            ..PopulationOptions::default()
        },
        &scalarizer,
        &mut ChaCha8Rng::seed_from_u64(2),
    );
    assert!(matches!(
        &swarm,
        Err(DesignOptError::InvalidInput(m))
            if m == "population merit policies take a scalar objective; remove the scalarizer"
    ));
    let mut vector = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls.set(calls.get() + 1);
        Ok(array![x[0], 4.0 - x[0]])
    };
    let mut pareto = ParetoProblem::new(&mut vector, &bounds);
    let pareto_result = pareto_search_with_domain(
        &mut pareto,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &ParetoSearchOptions {
            population_size: 4,
            max_iterations: 2,
            ..ParetoSearchOptions::default()
        },
        &policy,
        None,
    );
    assert!(matches!(&pareto_result, Err(DesignOptError::InvalidInput(m)) if m == expected));
    assert_eq!(calls.get(), 0, "no callback ran before a rejection");
}

#[test]
/// Scalar-merit rejects an option combination that it cannot apply before any callback:
/// the objective skip in every scalar method, and the scalar-merit mode in direct sampling and
/// Pareto search.
///
/// Regression: an option combination with no effect is silently accepted.
fn scalar_merit_rejects_skip_sampling_and_pareto() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let calls = Rc::new(Cell::new(0usize));
    let objective_calls = Rc::clone(&calls);
    let mut objective = move |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls.set(objective_calls.get() + 1);
        Ok(x[0])
    };
    let residual_calls = Rc::clone(&calls);
    let mut residuals = move |x: ArrayView1<'_, f64>| {
        residual_calls.set(residual_calls.get() + 1);
        ConstraintResiduals::new(array![2.0 - x[0]], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let skip = PopulationFeasibilityOptions {
        constraint_selection: ConstraintSelection::ScalarMerit,
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..PopulationFeasibilityOptions::default()
    };
    for method in 0..4 {
        let population = PopulationOptions {
            population_size: 4,
            max_iterations: 2,
            ..PopulationOptions::default()
        };
        let result = run_method(
            method,
            &mut problem,
            None,
            array![1.0].view(),
            Some(4),
            population,
            &skip,
            &mut ChaCha8Rng::seed_from_u64(2),
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "method {method}"
        );
    }
    let scalar_merit = selection_options(ConstraintSelection::ScalarMerit);
    let sampling = brute_force_sampling_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &BruteForceOptions {
            max_evaluations: 10,
            ..BruteForceOptions::default()
        },
        &scalar_merit,
        None,
    );
    assert!(matches!(sampling, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls.get(), 0);

    let mut vector = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls.set(calls.get() + 1);
        Ok(array![x[0], 4.0 - x[0]])
    };
    let mut pareto = ParetoProblem::new(&mut vector, &bounds);
    let pareto_result = pareto_search_with_domain(
        &mut pareto,
        None,
        &mut ChaCha8Rng::seed_from_u64(2),
        &ParetoSearchOptions {
            population_size: 4,
            max_iterations: 2,
            ..ParetoSearchOptions::default()
        },
        &scalar_merit,
        None,
    );
    assert!(matches!(
        pareto_result,
        Err(DesignOptError::InvalidInput(_))
    ));
    assert_eq!(calls.get(), 0, "no callback ran before a rejection");
}

/// Run differential evolution on `f(x) = x` over `[0, 4]` with the constraint `2 - x <= 0`, four
/// initial rows near 0.5, a population tolerance of 1.0, and three generations.
fn infeasible_agreement_run(selection: ConstraintSelection) -> FeasiblePopulationResult {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![2.0 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let population = PopulationOptions {
        population_size: 4,
        max_iterations: 3,
        population_tolerance: Some(1.0),
        ..PopulationOptions::default()
    };
    run_method(
        0,
        &mut problem,
        Some(&array![[0.5], [0.5], [0.5], [0.6]]),
        array![0.0].view(),
        None,
        population,
        &selection_options(selection),
        &mut ChaCha8Rng::seed_from_u64(5),
    )
    .unwrap()
}

#[test]
/// Under scalar-merit, merit agreement stops an infeasible population, and the infeasible
/// returned point makes the public status `Infeasible` without success. Feasible-first does not
/// stop the same population on spread.
///
/// Regression: the feasibility gate leaks into scalar-merit, or an infeasible convergence is
/// reported as success.
fn scalar_merit_spread_stop_reports_an_infeasible_point() {
    let scalar = infeasible_agreement_run(ConstraintSelection::ScalarMerit);
    assert_eq!(
        scalar.solver_status,
        FeasiblePopulationStop::PopulationSpread
    );
    assert_eq!(scalar.n_iterations, 1);
    assert!(!scalar.feasible);
    assert_eq!(scalar.public_status(), OptimizationStatus::Infeasible);
    assert!(!scalar.success);
    assert_eq!(
        scalar.point.as_ref(),
        scalar.best_merit.as_ref().map(|x| &x.point)
    );

    let feasible_first = infeasible_agreement_run(ConstraintSelection::FeasibleFirst);
    assert_eq!(
        feasible_first.solver_status,
        FeasiblePopulationStop::MaxIterations
    );
    assert_eq!(feasible_first.n_iterations, 3);
    assert!(!feasible_first.success);
}

#[test]
/// Under scalar-merit, a spread stop succeeds when the returned point is physically feasible,
/// although another member is infeasible. The swarm velocity bound of 0.8 keeps the particle that
/// starts at 3.0 above 2.2 (infeasible) and the others below 1.3.
///
/// Regression: scalar-merit success still requires every member to be feasible.
fn scalar_merit_spread_stop_succeeds_at_a_feasible_point() {
    let bounds = DesignBox::new(array![0.0], array![4.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let population = PopulationOptions {
        population_size: 4,
        max_iterations: 1,
        population_tolerance: Some(10.0),
        ..PopulationOptions::default()
    };
    let result = run_method(
        1,
        &mut problem,
        Some(&array![[0.5], [0.5], [0.5], [3.0]]),
        array![0.0].view(),
        None,
        population,
        &selection_options(ConstraintSelection::ScalarMerit),
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .unwrap();
    assert_eq!(
        result.solver_status,
        FeasiblePopulationStop::PopulationSpread
    );
    assert!(result.feasible);
    assert!(result.success);
    assert_eq!(result.public_status(), OptimizationStatus::Converged);
    assert!(!result.all_physical_feasible);
    let members = result.final_population.unwrap();
    assert!(members.iter().any(|x| x.point[0] >= 2.2));
    assert!(members.iter().filter(|x| x.point[0] <= 1.3).count() == 3);
}

/// Run one domain method with a convergence callback that always returns true, on a problem whose
/// every design violates its one inequality (residual 1.0, tolerance 0).
/// Output: the result and the number of callback calls.
fn always_converged_run(
    method: usize,
    feasibility: &PopulationFeasibilityOptions,
) -> (FeasiblePopulationResult, usize) {
    let bounds = DesignBox::new(array![-1.0], array![1.0]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let calls = Rc::new(Cell::new(0usize));
    let counter = Rc::clone(&calls);
    let mut convergence = move |_: &PopulationConvergenceState<'_>| -> Result<bool> {
        counter.set(counter.get() + 1);
        Ok(true)
    };
    let mut callbacks = PopulationCallbacks {
        convergence: Some(&mut convergence),
        ..PopulationCallbacks::default()
    };
    let population = PopulationOptions {
        population_size: 4,
        max_iterations: 3,
        ..PopulationOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let result = match method {
        0 => differential_evolution_with_callbacks(
            &mut problem,
            None,
            &mut rng,
            &DifferentialEvolutionOptions {
                population,
                ..DifferentialEvolutionOptions::default()
            },
            feasibility,
            &mut callbacks,
            None,
        ),
        1 => particle_swarm_with_callbacks(
            &mut problem,
            None,
            &mut rng,
            &ParticleSwarmOptions {
                population,
                ..ParticleSwarmOptions::default()
            },
            feasibility,
            &mut callbacks,
            None,
        ),
        2 => genetic_algorithm_with_callbacks(
            &mut problem,
            None,
            &mut rng,
            &GeneticAlgorithmOptions {
                population,
                ..GeneticAlgorithmOptions::default()
            },
            feasibility,
            &mut callbacks,
            &mut GeneticOperators::default(),
            None,
        ),
        _ => covariance_matrix_adaptation_with_callbacks(
            &mut problem,
            array![0.0].view(),
            &mut rng,
            &CovarianceMatrixAdaptationOptions {
                max_iterations: 3,
                population_size: Some(4),
                ..CovarianceMatrixAdaptationOptions::default()
            },
            feasibility,
            &mut callbacks,
            None,
        ),
    }
    .unwrap();
    (result, calls.get())
}

#[test]
/// Under feasible-first with the default `ContinueSearch`, a true custom decision does not stop a
/// population with an infeasible member, and the callback still runs after every generation.
/// `StopWithEvidence` and scalar-merit let the same decision stop the run, without success.
///
/// Regression: a custom decision stops an infeasible population under the default policy (the
/// earlier native rule), the callback stops running in every generation, or the gate leaks into
/// `StopWithEvidence` or scalar-merit runs.
fn custom_convergence_waits_for_a_feasible_population() {
    for method in 0..4 {
        let (result, calls) =
            always_converged_run(method, &PopulationFeasibilityOptions::default());
        assert_eq!(
            result.solver_status,
            FeasiblePopulationStop::MaxIterations,
            "method {method}"
        );
        assert_eq!(result.n_iterations, 3);
        assert_eq!(calls, 3);
        assert!(!result.success);
        assert!(!result.feasible);

        let evidence = PopulationFeasibilityOptions {
            infeasible_spread: InfeasibleSpreadPolicy::StopWithEvidence,
            ..PopulationFeasibilityOptions::default()
        };
        let (result, calls) = always_converged_run(method, &evidence);
        assert_eq!(
            result.solver_status,
            FeasiblePopulationStop::CustomConvergence,
            "method {method}"
        );
        assert_eq!(result.n_iterations, 1);
        assert_eq!(calls, 1);
        assert!(!result.success);

        let (result, _) =
            always_converged_run(method, &selection_options(ConstraintSelection::ScalarMerit));
        assert_eq!(
            result.solver_status,
            FeasiblePopulationStop::CustomConvergence,
            "method {method}"
        );
        assert_eq!(result.n_iterations, 1);
        assert_eq!(result.public_status(), OptimizationStatus::Infeasible);
        assert!(!result.success);
    }
}

#[test]
/// Under scalar-merit, a fixed domain whose only design has an infinite merit has no finite
/// candidate. The bounds `[0, 0]` leave one design, with objective 1 and inequality residual 0.
/// The design is physically feasible, but the logarithmic barrier rejects the boundary, so its
/// merit is `+inf`. Differential evolution, particle swarm, the genetic algorithm, and CMA-ES then
/// stop with `NoFiniteCandidate` and no success, as DesignOptPy does. With the residual -0.5 the
/// merit `1 + ln 2` is finite, and the same runs stop with a successful `FixedDomain`.
///
/// Regression: the fixed-domain stop qualifies the run with the finite original objective only, so
/// a run whose only design has an infinite merit reports `Converged` with `success == true`. CMA-ES
/// (method 3) stopped with `FixedDomain` without the fixed-domain rule of the other methods.
fn scalar_merit_fixed_domain_without_a_finite_merit_finds_no_candidate() {
    let bounds = DesignBox::new(array![0.0], array![0.0]).unwrap();
    let mut feasibility = selection_options(ConstraintSelection::ScalarMerit);
    feasibility.evaluation.penalty_constant = 1.0;
    feasibility.evaluation.inequality_barrier = Some(PenaltyFunction::new(logarithmic_barrier));
    for method in 0..4 {
        for residual in [0.0, -0.5] {
            let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> { Ok(1.0) };
            let mut residuals =
                |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![residual], array![]);
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
            )
            .unwrap();
            let mut problem = PopulationProblem::new(&mut objective, &bounds);
            problem.constraints = Some(&mut constraints);
            let population = PopulationOptions {
                population_size: 4,
                ..PopulationOptions::default()
            };
            let result = run_method(
                method,
                &mut problem,
                None,
                array![0.0].view(),
                None,
                population,
                &feasibility,
                &mut ChaCha8Rng::seed_from_u64(1),
            )
            .unwrap();
            assert!(result.feasible, "method {method}, residual {residual}");
            assert_eq!(result.objective_value, Some(1.0));
            assert_eq!(result.n_iterations, 0);
            if residual == 0.0 {
                assert_eq!(
                    result.solver_status,
                    FeasiblePopulationStop::NoFiniteCandidate,
                    "method {method}"
                );
                assert_eq!(
                    result.public_status(),
                    OptimizationStatus::NoFiniteCandidate
                );
                assert!(!result.success);
                assert_eq!(result.best_merit.and_then(|x| x.merit), Some(f64::INFINITY));
            } else {
                assert_eq!(
                    result.solver_status,
                    FeasiblePopulationStop::FixedDomain,
                    "method {method}"
                );
                assert_eq!(result.public_status(), OptimizationStatus::Converged);
                assert!(result.success);
            }
        }
    }
}
