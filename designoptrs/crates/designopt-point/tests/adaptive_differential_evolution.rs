//! Adaptive differential evolution controls, trial decisions, and parameter inheritance.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::population::*;
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Return the sphere objective for the reference cases and seeded runs.
fn sphere(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok(x.dot(&x))
}

#[test]
/// Invalid options and tied trials must agree with the DesignOptPy reference for every random stream.
fn differential_evolution_matches_reference_cases() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G071-adaptive-differential-evolution.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let options = DifferentialEvolutionOptions {
            control: DifferentialEvolutionControl::from_name(case["control"].as_str().unwrap())
                .unwrap(),
            population: PopulationOptions {
                population_size: case["population_size"].as_u64().unwrap_or(6) as usize,
                max_iterations: case["max_iterations"].as_u64().unwrap_or(2) as usize,
                ..Default::default()
            },
            mutation_factor: case["mutation_factor"].as_f64().unwrap_or(0.8),
            crossover_probability: case["crossover_probability"].as_f64().unwrap_or(0.5),
            learning_period: case["learning_period"].as_u64().unwrap_or(50) as usize,
            retain_adaptation: case["retain_adaptation"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        if let Some(error) = case.get("error") {
            assert_eq!(error, "ValueError");
            assert!(options.validate().is_err(), "{case}");
            continue;
        }
        let bounds = DesignBox::new(
            serde_json::from_value::<Vec<f64>>(case["lower"].clone())
                .unwrap()
                .into(),
            serde_json::from_value::<Vec<f64>>(case["upper"].clone())
                .unwrap()
                .into(),
        )
        .unwrap();
        let initial = Array2::from_shape_fn(
            (options.population.population_size, bounds.dimension()),
            |(i, j)| case["initial_design"][i][j].as_f64().unwrap(),
        );
        let result = differential_evolution(
            &mut sphere,
            &bounds,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &options,
            None,
        )
        .unwrap();
        assert_eq!(case["status"], result.status.status().as_str());
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["objective_value"], result.objective_value.unwrap());
        let Some(PopulationDetails::DifferentialEvolution {
            accepted,
            adaptation: Some(controls),
            ..
        }) = &result.history[0].details
        else {
            panic!("missing controls")
        };
        assert_eq!(json!(accepted), case["accepted"]);
        let diagnostics = json!(controls);
        for (key, value) in case["adaptation"].as_object().unwrap() {
            assert_eq!(&diagnostics[key], value, "{key}");
        }
    }
}

/// Run repeated generations so that even short histories depend on earlier learning.
fn fixture(control: DifferentialEvolutionControl) -> DifferentialEvolutionOptions {
    DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 16,
            max_iterations: 8,
            population_tolerance: None,
            convergence_tolerance: None,
            ..Default::default()
        },
        control,
        learning_period: if control == DifferentialEvolutionControl::Sade {
            2
        } else {
            50
        },
        retain_adaptation: true,
        ..Default::default()
    }
}

/// Return the same random stream for comparisons of diagnostic settings.
fn run(options: &DifferentialEvolutionOptions) -> PopulationResult {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    differential_evolution(
        &mut sphere,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(17),
        options,
        None,
    )
    .unwrap()
}

#[test]
/// Accepted jDE trials inherit both parameters. Rejected trials leave both parameters unchanged.
fn jde_inherits_only_accepted_parameters() {
    let options = DifferentialEvolutionOptions {
        mutation_factor: 1.4,
        crossover_probability: 0.1,
        ..fixture(DifferentialEvolutionControl::Jde)
    };
    let mut members = vec![(1.4, 0.1); options.population.population_size];
    let mut refreshed = [false; 2];
    for record in run(&options).history {
        let Some(PopulationDetails::DifferentialEvolution {
            accepted,
            adaptation: Some(a),
            strategy_indices: None,
            donor_indices,
            ..
        }) = record.details
        else {
            panic!("missing jDE controls")
        };
        assert_eq!(donor_indices.ncols(), 3);
        let factors = a.member_mutation_factors.unwrap();
        let probabilities = a.member_crossover_probabilities.unwrap();
        for (i, member) in members.iter_mut().enumerate() {
            let trial = (a.mutation_factors[i], a.crossover_probabilities[i]);
            // A refreshed F cannot return to the initial value above the draw range.
            if trial.0 != member.0 {
                assert!((0.1..=1.0).contains(&trial.0));
            }
            assert!((0.0..=1.0).contains(&trial.1));
            if trial != *member {
                refreshed[usize::from(accepted[i])] = true;
            }
            if accepted[i] {
                *member = trial;
            }
            assert_eq!((factors[i], probabilities[i]), *member);
        }
    }
    assert_eq!(refreshed, [true; 2]);
}

#[test]
/// A two-generation learning window must move independently of the records kept in history.
fn sade_learns_from_previous_attempts_and_successes() {
    let mut options = fixture(DifferentialEvolutionControl::Sade);
    let result = run(&options);
    let mut attempts = Vec::<[usize; 4]>::new();
    let mut successes = Vec::<[usize; 4]>::new();
    let mut samples = Vec::<[Vec<f64>; 3]>::new();
    let mut means = [0.5; 3];
    for record in &result.history {
        let Some(PopulationDetails::DifferentialEvolution {
            accepted,
            adaptation: Some(a),
            strategy_indices: Some(strategies),
            ..
        }) = &record.details
        else {
            panic!("missing SaDE controls")
        };
        let mut rates = [1.0; 4];
        if attempts.len() == 2 {
            for k in 0..4 {
                let count = attempts[0][k] + attempts[1][k];
                rates[k] = (successes[0][k] + successes[1][k]) as f64 / count.max(1) as f64 + 0.01;
                if k < 3 {
                    let mut sample = samples[0][k].clone();
                    sample.extend(&samples[1][k]);
                    sample.sort_by(f64::total_cmp);
                    let n = sample.len();
                    if n > 0 {
                        means[k] = (sample[(n - 1) / 2] + sample[n / 2]) / 2.0;
                    }
                }
            }
            attempts.remove(0);
            successes.remove(0);
            samples.remove(0);
        }
        let total: f64 = rates.iter().sum();
        assert_eq!(a.strategy_probabilities, Some(rates.map(|r| r / total)));
        assert_eq!(a.crossover_means, Some(means));
        let mut count = [0; 4];
        let mut won = [0; 4];
        let mut draws: [Vec<f64>; 3] = Default::default();
        for (i, &k) in strategies.iter().enumerate() {
            count[k] += 1;
            if accepted[i] {
                won[k] += 1;
                if k < 3 {
                    draws[k].push(a.crossover_probabilities[i]);
                }
            }
        }
        attempts.push(count);
        successes.push(won);
        samples.push(draws);
        assert_eq!(a.strategy_attempts.as_ref().unwrap(), &attempts);
        assert_eq!(a.strategy_successes.as_ref().unwrap(), &successes);
    }
    options.retain_adaptation = false;
    options.population.history.limit = Some(1);
    let thin = run(&options);
    assert_eq!(thin.counts, result.counts);
    assert_eq!(thin.point, result.point);
    let Some(PopulationDetails::DifferentialEvolution {
        adaptation: None,
        strategy_indices: Some(_),
        starting_best_index: Some(_),
        trials,
        ..
    }) = &thin.history[0].details
    else {
        panic!("expected SaDE decisions without learning diagnostics")
    };
    let Some(PopulationDetails::DifferentialEvolution { trials: full, .. }) =
        &result.history.last().unwrap().details
    else {
        panic!("missing trials")
    };
    assert_eq!(trials, full);
}

#[test]
/// Rebuild each strategy from the starting population, including projection and skipped crossover.
fn sade_replays_mixed_domain_trials() {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let mut objective = sphere;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let options = fixture(DifferentialEvolutionControl::Sade);
    let result = differential_evolution_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(31),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    let mut seen = [false; 4];
    for record in result.history {
        let Some(PopulationDetails::DifferentialEvolution {
            starting_population: start,
            donor_indices,
            strategy_indices: Some(strategies),
            starting_best_index: Some(best),
            adaptation: Some(a),
            donors,
            trials,
            donor_coordinates,
            recombination_factors,
            forced_coordinates,
            ..
        }) = record.details
        else {
            panic!("missing SaDE controls")
        };
        assert_eq!(donor_indices.ncols(), 5);
        for (i, &strategy) in strategies.iter().enumerate() {
            assert!(sphere(start.row(best)).unwrap() <= sphere(start.row(i)).unwrap());
            seen[strategy] = true;
            let ids = donor_indices.row(i);
            for (p, &index) in ids.iter().enumerate() {
                assert_ne!(index, i);
                assert!(ids.iter().take(p).all(|&previous| index != previous));
            }
            let f = a.mutation_factors[i];
            let k = a.attraction_factors.as_ref().unwrap()[i];
            let cr = a.crossover_probabilities[i];
            assert_eq!(cr.is_nan(), strategy == 3);
            assert_eq!(k.is_nan(), strategy != 3);
            assert_eq!(forced_coordinates[i].is_none(), strategy == 3);
            for j in 0..start.ncols() {
                let x = start[(i, j)];
                let [r1, r2, r3, r4, r5] = [0, 1, 2, 3, 4].map(|p| start[(ids[p], j)]);
                let raw = match strategy {
                    0 => r1 + f * (r2 - r3),
                    1 => x + f * ((start[(best, j)] - x) + (r1 - r2) + (r3 - r4)),
                    2 => r1 + f * ((r2 - r3) + (r4 - r5)),
                    _ => x + k * (r1 - x) + f * (r2 - r3),
                };
                let clipped = raw.clamp(-2.0, 2.0);
                let donor = if j == 0 {
                    clipped.round_ties_even()
                } else {
                    clipped
                };
                assert_eq!(donors[(i, j)], donor);
                let draw = recombination_factors[(i, j)];
                assert_eq!(draw.is_nan(), strategy == 3);
                let crossed = strategy == 3 || forced_coordinates[i] == Some(j) || draw < cr;
                assert_eq!(donor_coordinates[(i, j)], crossed);
                assert_eq!(trials[(i, j)], if crossed { donor } else { x });
            }
        }
    }
    assert!(seen.into_iter().all(|used| used));
}
