//! Random decision draws and mutation vectors in the differential-evolution and genetic records.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::population::*;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the three-variable sphere objective, the fixture of every test in this file.
fn sphere(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok(x.iter().map(|v| v * v).sum())
}

/// Return the box `[-2, 2]^3` of the fixture.
fn fixture_box() -> DesignBox {
    DesignBox::new(array![-2.0, -2.0, -2.0], array![2.0, 2.0, 2.0]).unwrap()
}

/// Return the shared population controls: `size` members, three generations, retained details.
fn population(size: usize, algorithm_details: bool) -> PopulationOptions {
    PopulationOptions {
        population_size: size,
        max_iterations: 3,
        population_tolerance: None,
        history: PopulationHistoryOptions {
            algorithm_details,
            ..PopulationHistoryOptions::default()
        },
        ..PopulationOptions::default()
    }
}

/// Run plain or domain differential evolution on the fixture and return the details of every generation.
fn differential_details(crossover: DifferentialCrossover, domain: bool) -> Vec<PopulationDetails> {
    let bounds = fixture_box();
    let options = DifferentialEvolutionOptions {
        population: population(6, true),
        crossover,
        ..DifferentialEvolutionOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let mut objective = sphere;
    if domain {
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        differential_evolution_with_domain(
            &mut problem,
            None,
            &mut rng,
            &options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap()
        .history
        .into_iter()
        .filter_map(|record| record.details)
        .collect()
    } else {
        differential_evolution(&mut objective, &bounds, None, &mut rng, &options, None)
            .unwrap()
            .history
            .into_iter()
            .filter_map(|record| record.details)
            .collect()
    }
}

#[test]
/// Each differential-evolution record explains its crossover and mutation decisions.
fn differential_evolution_records_explain_crossover_and_mutation() {
    let bounds = fixture_box();
    for crossover in [
        DifferentialCrossover::Binomial,
        DifferentialCrossover::WholeVector,
    ] {
        for domain in [false, true] {
            let details = differential_details(crossover, domain);
            assert_eq!(details.len(), 3);
            for record in &details {
                let PopulationDetails::DifferentialEvolution {
                    starting_population,
                    donor_indices,
                    base_vectors,
                    difference_vectors,
                    donors,
                    donor_coordinates,
                    recombination_factors,
                    forced_coordinates,
                    ..
                } = record
                else {
                    panic!("differential-evolution details expected");
                };
                assert_eq!(donor_indices.ncols(), 3);
                for (row, indices) in donor_indices.rows().into_iter().enumerate() {
                    let (a, b, c) = (indices[0], indices[1], indices[2]);
                    for column in 0..3 {
                        let draw = recombination_factors[(row, column)];
                        let decision = donor_coordinates[(row, column)];
                        if crossover == DifferentialCrossover::Binomial {
                            let forced = forced_coordinates[row] == Some(column);
                            assert_eq!(draw.is_nan(), forced, "NaN only at the forced coordinate");
                            assert_eq!(decision, forced || draw < 0.5);
                        } else {
                            assert_eq!(draw, recombination_factors[(row, 0)]);
                            assert_eq!(decision, draw < 0.5);
                        }
                        assert!(draw.is_nan() || (0.0..1.0).contains(&draw));
                        let base = starting_population[(a, column)];
                        let difference =
                            starting_population[(b, column)] - starting_population[(c, column)];
                        assert_eq!(base_vectors[(row, column)], base);
                        assert_eq!(difference_vectors[(row, column)], difference);
                        assert_eq!(
                            donors[(row, column)],
                            (base + 0.8 * difference)
                                .clamp(bounds.lower()[column], bounds.upper()[column])
                        );
                    }
                }
            }
        }
    }
}

/// Result summary of a seeded run: the point, the objective, and the objective rows.
type RunSummary = (Option<Vec<f64>>, Option<f64>, usize);

/// Run plain or domain genetic search on the fixture and return the result summary and the details.
fn genetic_run(domain: bool, algorithm_details: bool) -> (RunSummary, Vec<PopulationDetails>) {
    let bounds = fixture_box();
    let options = GeneticAlgorithmOptions {
        population: population(7, algorithm_details),
        crossover_rate: 0.6,
        mutation_rate: 0.5,
        ..GeneticAlgorithmOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let mut objective = sphere;
    if domain {
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let result = genetic_algorithm_with_domain(
            &mut problem,
            None,
            &mut rng,
            &options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap();
        (
            (
                result.point.map(|x| x.to_vec()),
                result.objective_value,
                result.counts.objective,
            ),
            result
                .history
                .into_iter()
                .filter_map(|record| record.details)
                .collect(),
        )
    } else {
        let result =
            genetic_algorithm(&mut objective, &bounds, None, &mut rng, &options, None).unwrap();
        (
            (
                result.point.map(|x| x.to_vec()),
                result.objective_value,
                result.counts.objective,
            ),
            result
                .history
                .into_iter()
                .filter_map(|record| record.details)
                .collect(),
        )
    }
}

#[test]
/// Each genetic record explains its crossover and mutation decisions with its draws.
fn genetic_records_explain_crossover_and_mutation() {
    for domain in [false, true] {
        // Population 7 is odd, so the last row has no crossover partner.
        let (_, details) = genetic_run(domain, true);
        assert_eq!(details.len(), 3);
        for record in &details {
            let PopulationDetails::Genetic {
                crossed,
                crossover_factors,
                mutated,
                mutation_factors,
                ..
            } = record
            else {
                panic!("genetic details expected");
            };
            assert_eq!(crossover_factors.len(), 3);
            assert_eq!(mutation_factors.len(), 7);
            for (pair, &draw) in crossover_factors.iter().enumerate() {
                assert!((0.0..1.0).contains(&draw));
                assert_eq!(crossed[2 * pair], draw < 0.6, "domain {domain}");
                assert_eq!(crossed[2 * pair + 1], draw < 0.6, "domain {domain}");
            }
            assert!(!crossed[6], "the row without a partner never crosses");
            for (row, &draw) in mutation_factors.iter().enumerate() {
                assert!((0.0..1.0).contains(&draw));
                assert_eq!(mutated[row], draw < 0.5, "domain {domain}");
            }
        }
    }
}

#[test]
/// Recording the draws adds no draw, so a seeded run gives the same result with and without details.
fn recorded_draws_do_not_change_seeded_runs() {
    for domain in [false, true] {
        assert_eq!(genetic_run(domain, true).0, genetic_run(domain, false).0);
    }
    let bounds = fixture_box();
    for domain in [false, true] {
        let mut summaries = Vec::new();
        for details in [true, false] {
            let options = DifferentialEvolutionOptions {
                population: population(6, details),
                ..DifferentialEvolutionOptions::default()
            };
            let mut rng = ChaCha8Rng::seed_from_u64(4);
            let mut objective = sphere;
            let summary = if domain {
                let mut problem = PopulationProblem::new(&mut objective, &bounds);
                let result = differential_evolution_with_domain(
                    &mut problem,
                    None,
                    &mut rng,
                    &options,
                    &PopulationFeasibilityOptions::default(),
                    None,
                )
                .unwrap();
                (result.point, result.objective_value, result.counts)
            } else {
                let result =
                    differential_evolution(&mut objective, &bounds, None, &mut rng, &options, None)
                        .unwrap();
                (result.point, result.objective_value, result.counts)
            };
            summaries.push(summary);
        }
        assert_eq!(summaries[0], summaries[1], "domain {domain}");
    }
}
