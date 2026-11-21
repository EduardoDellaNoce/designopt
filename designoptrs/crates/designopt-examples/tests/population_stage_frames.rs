//! Protect the conversion of retained population runs into stage-view frames.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::population_stages::{PopulationStageFigureOptions, population_stage_view};
use designopt_plotting::{PlotOptions, PopulationStage, population_stage_data};
use designopt_point::population::{
    CovarianceMatrixAdaptationOptions, DifferentialEvolutionOptions, GeneticAlgorithmOptions,
    ParticleSwarmOptions, PopulationHistoryOptions, PopulationOptions, PopulationResult,
    covariance_matrix_adaptation, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Population controls of the tests: 8 members, 5 generations, every second record retained.
fn population(algorithm_details: bool) -> PopulationOptions {
    PopulationOptions {
        population_size: 8,
        max_iterations: 5,
        population_tolerance: None,
        history: PopulationHistoryOptions {
            stride: 2,
            algorithm_details,
            ..PopulationHistoryOptions::default()
        },
        ..PopulationOptions::default()
    }
}

/// Seeded differential-evolution, genetic-algorithm, and particle-swarm runs give one frame per
/// retained record, with the record's iteration, and the contour grid costs one objective call
/// per grid point outside the solver counts.
///
/// Fixture: a two-variable sphere on `[-1, 1]^2`, seed 4, 8 members, 5 generations, and
/// `history.stride = 2`, so iterations 1, 2, 4, and 5 are retained; `show_contour` with
/// `contour_resolution = 5` and a counting objective. In the survivor panel of every
/// differential-evolution and genetic-algorithm frame, the kept and discarded markers add up to
/// twice the member count (each member and its candidate). Counts compare exactly.
///
/// Regression: frames renumbered by sparse retention, lost survivors, or contour calls counted in
/// the solver result.
#[test]
fn seeded_population_runs_give_one_frame_per_retained_record() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let calls = Cell::new(0usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x.dot(&x))
    };
    let plot = PlotOptions {
        width: 330,
        height: 300,
        ..PlotOptions::default()
    };
    for stage in [
        PopulationStage::DifferentialEvolution,
        PopulationStage::GeneticAlgorithm,
        PopulationStage::ParticleSwarm,
    ] {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let result: PopulationResult = match stage {
            PopulationStage::DifferentialEvolution => differential_evolution(
                &mut objective,
                &bounds,
                None,
                &mut rng,
                &DifferentialEvolutionOptions {
                    population: population(true),
                    ..DifferentialEvolutionOptions::default()
                },
                None,
            )?,
            PopulationStage::GeneticAlgorithm => genetic_algorithm(
                &mut objective,
                &bounds,
                None,
                &mut rng,
                &GeneticAlgorithmOptions {
                    population: population(true),
                    ..GeneticAlgorithmOptions::default()
                },
                None,
            )?,
            PopulationStage::ParticleSwarm => particle_swarm(
                &mut objective,
                &bounds,
                None,
                &mut rng,
                &ParticleSwarmOptions {
                    population: population(true),
                    ..ParticleSwarmOptions::default()
                },
                None,
            )?,
        };
        let iterations: Vec<usize> = result.history.iter().map(|r| r.iteration).collect();
        assert_eq!(iterations, [1, 2, 4, 5], "{stage:?}");
        let counts = result.counts;
        let before = calls.get();
        let view = population_stage_view(
            &result,
            &bounds,
            Some(&mut objective),
            &PopulationStageFigureOptions {
                contour_resolution: 5,
                ..PopulationStageFigureOptions::default()
            },
        )?;
        assert_eq!(
            calls.get() - before,
            25,
            "{stage:?}: one call per grid point"
        );
        assert_eq!(result.counts, counts);
        assert_eq!(view.frame_count(), iterations.len());
        for (k, &iteration) in iterations.iter().enumerate() {
            let data = population_stage_data(
                &view.history,
                Some(k),
                view.contour.as_ref(),
                &view.options,
            )?;
            assert_eq!(data.stage, stage);
            assert_eq!(data.iteration, iteration);
            assert!(
                data.title[0].contains(&format!("iteration {iteration},")),
                "{:?}",
                data.title
            );
            if stage != PopulationStage::ParticleSwarm {
                let survivors: usize = data.panels[3].layers.iter().map(|l| l.points.len()).sum();
                assert_eq!(survivors, 16, "{stage:?}, frame {k}");
            }
            assert!(view.svg(Some(k), &plot)?.plotted > 0);
        }
        // Drawing the frames needs no further objective call.
        assert_eq!(calls.get() - before, 25);
    }
    Ok(())
}

/// Runs without algorithm details, covariance matrix adaptation runs, and a contour request
/// without its objective (or an objective without a contour) are input errors.
///
/// Fixture: the sphere runs of the frame test with `algorithm_details = false`, a two-generation
/// covariance matrix adaptation run, and a differential-evolution run with details.
///
/// Regression: a view that reconstructs missing evidence, draws a covariance matrix adaptation run
/// as a stage view, or silently ignores the contour request or the objective.
#[test]
fn missing_details_and_cma_records_are_input_errors() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x.dot(&x)) };
    let options = PopulationStageFigureOptions::default();
    let without_details = differential_evolution(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &DifferentialEvolutionOptions {
            population: population(false),
            ..DifferentialEvolutionOptions::default()
        },
        None,
    )?;
    assert!(matches!(
        population_stage_view(&without_details, &bounds, Some(&mut objective), &options),
        Err(DesignOptError::InvalidInput(_))
    ));
    let cma = covariance_matrix_adaptation(
        &mut objective,
        &bounds,
        array![0.5, 0.5].view(),
        &mut ChaCha8Rng::seed_from_u64(4),
        &CovarianceMatrixAdaptationOptions {
            max_iterations: 2,
            ..CovarianceMatrixAdaptationOptions::default()
        },
        None,
    )?;
    assert!(matches!(
        population_stage_view(&cma, &bounds, Some(&mut objective), &options),
        Err(DesignOptError::InvalidInput(_))
    ));
    let with_details = differential_evolution(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &DifferentialEvolutionOptions {
            population: population(true),
            ..DifferentialEvolutionOptions::default()
        },
        None,
    )?;
    assert!(matches!(
        population_stage_view(&with_details, &bounds, None, &options),
        Err(DesignOptError::InvalidInput(_))
    ));
    let no_contour = PopulationStageFigureOptions {
        show_contour: false,
        ..PopulationStageFigureOptions::default()
    };
    assert!(matches!(
        population_stage_view(&with_details, &bounds, Some(&mut objective), &no_contour),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(population_stage_view(&with_details, &bounds, None, &no_contour).is_ok());
    Ok(())
}
