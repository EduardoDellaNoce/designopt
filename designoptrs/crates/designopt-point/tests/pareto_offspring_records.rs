//! Offspring of the Pareto generation records.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::population::*;
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the two objectives `(x0, (1 + x1) * (1 - sqrt(x0 / (1 + x1))))`, a two-variable front
/// of the ZDT1 type on `[0, 1]^2`.
fn front(x: ArrayView1<'_, f64>) -> Array1<f64> {
    let g = 1.0 + x[1];
    array![x[0], g * (1.0 - (x[0] / g).sqrt())]
}

/// Return Pareto options of the fixture: population 12, offspring 6, eight generations, and
/// population snapshots in the records when `populations` is true.
fn options(populations: bool) -> ParetoSearchOptions {
    ParetoSearchOptions {
        population_size: 12,
        offspring_size: Some(6),
        max_iterations: 8,
        max_stall_iterations: 100,
        history: PopulationHistoryOptions {
            populations,
            ..PopulationHistoryOptions::default()
        },
        ..ParetoSearchOptions::default()
    }
}

#[test]
/// Each retained Pareto record keeps the children of its generation with their objective vectors.
///
/// Fixture: `front` on `[0, 1]^2`, population 12, offspring 6, eight generations, and
/// `ChaCha8Rng` seed 5, through `pareto_search` and `pareto_search_with_domain`. With population
/// snapshots, every record holds six offspring rows inside the box, and each objective vector
/// equals the callback value at its row exactly. Without snapshots, the field is `None`, and the
/// archive is the same.
///
/// Regression: the records lose the evaluated offspring, or keep rows that were not evaluated.
fn pareto_records_keep_the_evaluated_offspring() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut archives = Vec::new();
    for populations in [true, false] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(front(x)) };
        let result = pareto_search(
            &mut objective,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &options(populations),
            None,
        )
        .unwrap();
        assert_eq!(result.history.len(), 8);
        for record in &result.history {
            let Some(offspring) = &record.offspring else {
                assert!(!populations, "snapshots keep the offspring");
                continue;
            };
            assert!(populations);
            assert_eq!(offspring.points.dim(), (6, 2));
            for (row, values) in offspring
                .points
                .rows()
                .into_iter()
                .zip(&offspring.objectives)
            {
                assert!(row.iter().all(|x| (0.0..=1.0).contains(x)));
                assert_eq!(values.as_ref().unwrap(), &front(row));
            }
        }
        archives.push(result.pareto_designs);
    }
    assert_eq!(archives[0], archives[1]);

    let mut domain_archives = Vec::new();
    for populations in [true, false] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(front(x)) };
        let mut problem = ParetoProblem::new(&mut objective, &bounds);
        let result = pareto_search_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &options(populations),
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap();
        assert_eq!(result.history.len(), 8);
        for record in &result.history {
            let Some(offspring) = &record.offspring else {
                assert!(!populations, "snapshots keep the offspring");
                continue;
            };
            assert!(populations);
            assert_eq!(offspring.len(), 6);
            for child in offspring {
                assert!(child.point.iter().all(|x| (0.0..=1.0).contains(x)));
                assert_eq!(
                    child.objectives.as_ref().unwrap(),
                    &front(child.point.view())
                );
            }
        }
        domain_archives.push(
            result
                .archive
                .iter()
                .map(|row| row.point.to_vec())
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(domain_archives[0], domain_archives[1]);
}
