//! Protect the conversion of retained population runs into stage-view frames and their frame
//! sequences. The GIF part of `selected_pair_frames_form_a_frame_sequence` runs with
//! `cargo test -p designopt-examples --features gif-export --test population_stage_frames`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::population_stages::{PopulationStageFigureOptions, population_stage_view};
use designopt_plotting::animation::{AnimationOptions, FRAME_MANIFEST_FILE, write_frame_sequence};
use designopt_plotting::output::write_gallery_index;
use designopt_plotting::{
    PlotOptions, PopulationStage, PopulationStageOptions, population_stage_data,
};
use designopt_point::population::{
    CovarianceMatrixAdaptationOptions, DifferentialEvolutionOptions, GeneticAlgorithmOptions,
    ParticleSwarmOptions, PopulationHistoryOptions, PopulationOptions, PopulationResult,
    covariance_matrix_adaptation, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// A unique folder below the system temporary folder, created on construction and removed with
/// everything in it on drop, also when a test fails.
struct ScratchFolder(PathBuf);

impl ScratchFolder {
    /// Create a new empty folder that no other test or process uses.
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "designopt-stage-frames-{label}-{}-{nonce:x}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that the test wrote.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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

/// The frames of a selected-pair stage view form a frame sequence that the run-folder index plays
/// with a slider, and, with the `gif-export` feature, a GIF with one frame per retained record.
///
/// Fixture: a three-variable sphere on `[-1, 1]^3`, differential evolution with seed 4, 8
/// members, 5 generations, and every second record retained (iterations 1, 2, 4, and 5), drawn
/// with `selected_pairs = [[0, 2]]` (one pair, so a 2 x 2 grid of the four stages). Three variables
/// draw no contour, so no objective is passed. The frames go to
/// `differential_evolution_progress/frame_0000.svg` to `frame_0003.svg` with the manifest
/// `frames.json` in a scratch folder that the test removes. The index page has one range slider
/// and shows the last frame first. Counts and names compare exactly.
///
/// Regression: stage frames that the frame writer, the slider page, or the GIF export cannot read,
/// or a pair selection that does not reach the frames.
#[test]
fn selected_pair_frames_form_a_frame_sequence() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0, -1.0], array![1.0, 1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x.dot(&x)) };
    let result = differential_evolution(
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
    let options = PopulationStageFigureOptions {
        stage: PopulationStageOptions {
            selected_pairs: Some(vec![[0, 2]]),
            ..PopulationStageOptions::default()
        },
        ..PopulationStageFigureOptions::default()
    };
    let view = population_stage_view(&result, &bounds, None, &options)?;
    assert_eq!(view.frame_count(), 4);
    let data = population_stage_data(&view.history, Some(0), None, &view.options)?;
    assert_eq!((data.pairs, data.grid), (vec![[0, 2]], [2, 2]));
    let plot = PlotOptions {
        width: 330,
        height: 300,
        ..PlotOptions::default()
    };
    let scratch = ScratchFolder::new("selected-pair");
    let name = "differential_evolution_progress";
    let sequence = write_frame_sequence(
        &scratch.0,
        name,
        view.frame_count(),
        &AnimationOptions::default(),
        |k| view.svg(Some(k), &plot),
    )?;
    let folder = scratch.0.join(name);
    let files: Vec<PathBuf> = (0..4)
        .map(|k| folder.join(format!("frame_{k:04}.svg")))
        .collect();
    assert_eq!(sequence.frames, [0, 1, 2, 3]);
    assert_eq!(sequence.files.len(), files.len());
    for (written, expected) in sequence.files.iter().zip(&files) {
        assert_eq!(written.file_name(), expected.file_name());
        assert!(expected.is_file(), "{}", expected.display());
    }
    assert!(folder.join(FRAME_MANIFEST_FILE).is_file());
    write_gallery_index(&scratch.0, "Stage frames")?.expect("index page");
    let page = fs::read_to_string(scratch.0.join("index.html")).unwrap();
    assert_eq!(page.matches("<input type=\"range\"").count(), 1);
    assert!(page.contains(&format!("<img src=\"{name}/frame_0003.svg\"")));
    #[cfg(feature = "gif-export")]
    {
        use designopt_plotting::animation::{GifOptions, write_gif};
        let summary = write_gif(
            scratch.0.join(format!("{name}.gif")),
            view.frame_count(),
            AnimationOptions::default().frames_per_second,
            &GifOptions::default(),
            |k| view.svg(Some(k), &plot),
        )?;
        assert_eq!(summary.frame_count, view.frame_count());
    }
    Ok(())
}
