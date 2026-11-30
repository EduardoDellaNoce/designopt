//! Replay four population searches in the population progress views, stage by stage.
//! From `designoptrs`: `cargo run -p designopt-examples --bin population_progress_views`.
//! A plain run saves its console lines and six views in a new run folder below `RESULTS`, then opens the
//! figure index: `genetic_algorithm_progress.svg`, `differential_evolution_progress.svg`,
//! `particle_swarm_progress.svg`, `population_progress.svg`, `objective_progress_2d.svg`, and
//! `objective_progress_3d.svg`. Each view also gets a numbered frame sequence of the same name, one
//! frame per saved iteration, which the figure index plays with a slider. Add `--no-show` to keep the
//! viewer closed, or `--no-save` to write no file.
//!
//! The lesson runs four population searches with eight members each and a fixed number of iterations:
//! the genetic algorithm, differential evolution, and particle swarm optimization on the Himmelblau
//! function `(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` in `[-4, 4]^2` (four minima with the value 0), and
//! differential evolution on the three-variable sphere `sum((x - [1, -1, 0.5])^2)` in `[-2, 2]^3`, with
//! the minimum `[1, -1, 0.5]`. Each search samples its first population (no initial design) from its
//! own `ChaCha8Rng` with the seed. Both population tolerances are `None`, which disables the
//! convergence test, so every search records exactly `max_iterations` iterations; each record is one
//! slider position.
//!
//! The views, in this order: (1) genetic-algorithm stages: fitness-based parent selection, crossover,
//! mutation, and survivor selection; (2) differential-evolution stages: donor selection, the donor
//! vectors `x_r1 + F (x_r2 - x_r3)`, binomial recombination, and selection; (3) particle-swarm state:
//! positions, personal and swarm best positions, and velocity arrows; (4) the algorithm-independent
//! current and next population of the swarm; (5) the population on the objective contours beside the
//! best-objective history, for the two-variable differential evolution; (6) the same view for the
//! three-variable sphere, one panel per variable pair, without contours.
//!
//! Theory: a population solver changes many designs per iteration. Each panel shows a projection on two
//! coordinates, so more variables need one panel per pair. The stage panels show how each algorithm
//! builds its next population. The views replay the saved records, converted by
//! `designopt_examples::population_stages` and `designopt_examples::progress_views`; only the contour
//! backgrounds evaluate the objective again, outside the solver counts. The Himmelblau function has
//! four minima, so the searches can end in different minima. Native seeds do not reproduce the NumPy
//! draws of DesignOptPy, so the populations differ from the DesignOptPy lesson.
//!
//! Options (checked before the run folder opens): `--max-iterations N` (a positive integer, default 12)
//! and `--seed N` (a nonnegative integer, default 5). `--help` lists the options. The lesson returns an
//! error when a search does not record exactly `max_iterations` iterations. "Feasible" in this lesson refers to the bounds of
//! the optimization problems only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_examples::population_stages::{PopulationStageFigureOptions, population_stage_view};
use designopt_examples::progress_views::{objective_replay, population_frames, save_frames};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, RunOutput, say};
use designopt_plotting::animation::AnimationOptions;
use designopt_plotting::{
    FieldLimits, LandscapeOptions, ObjectiveProgressOptions, PairContour, PlotOptions,
    PopulationProgressData, PopulationProgressOptions, objective_landscape, objective_progress_svg,
    population_progress_svg,
};
use designopt_point::population::{
    DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationOptions,
    PopulationResult, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The four minima of the Himmelblau function, each with the value zero.
const HIMMELBLAU_MINIMA: [[f64; 2]; 4] = [
    [3.0, 2.0],
    [-2.805_118_086_952_745, 3.131_312_518_250_573],
    [-3.779_310_253_377_747, -3.283_185_991_286_169_6],
    [3.584_428_340_330_491_7, -1.848_126_526_964_403_4],
];

/// Minimum of the three-variable sphere of the lesson, with the value 0.
const SPHERE_CENTER: [f64; 3] = [1.0, -1.0, 0.5];

/// Members of every population of the lesson.
const POPULATION_SIZE: usize = 8;

/// Return the Himmelblau function `(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` at one design.
fn himmelblau(x: ArrayView1<'_, f64>) -> Result<f64> {
    let (first, second) = (x[0] * x[0] + x[1] - 11.0, x[0] + x[1] * x[1] - 7.0);
    Ok(first * first + second * second)
}

/// Return the squared distance of one design to [`SPHERE_CENTER`].
fn sphere(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok(x.iter()
        .zip(SPHERE_CENTER)
        .map(|(value, center)| (value - center) * (value - center))
        .sum())
}

/// Print the status, iterations, best design, objective, and nearest reference of one search, the line
/// of the DesignOptPy lesson (four significant digits; the distance with three).
///
/// Inputs: the run output, the display name, the result, and the known minima, one per entry.
/// Errors: `InvalidInput` when the result holds no design.
fn print_search(
    out: &RunOutput,
    name: &str,
    result: &PopulationResult,
    references: &[&[f64]],
) -> Result<()> {
    let point = result
        .point
        .as_ref()
        .ok_or_else(|| DesignOptError::InvalidInput(format!("{name} returned no design")))?;
    let distance = |reference: &[f64]| {
        point
            .iter()
            .zip(reference)
            .map(|(x, r)| (x - r) * (x - r))
            .sum::<f64>()
            .sqrt()
    };
    let (nearest, gap) = references
        .iter()
        .map(|reference| (*reference, distance(reference)))
        .fold((references[0], f64::INFINITY), |best, candidate| {
            if candidate.1 < best.1 {
                candidate
            } else {
                best
            }
        });
    let list = |values: &mut dyn Iterator<Item = f64>| {
        let entries: Vec<String> = values.map(|v| format_general(v, 4)).collect();
        format!("[{}]", entries.join(", "))
    };
    say!(
        out,
        "{name}: status {}; iterations {}; best design {}; objective {}; nearest reference {} at distance {}",
        result.public_status().as_str(),
        result.n_iterations,
        list(&mut point.iter().copied()),
        format_general(result.objective_value.unwrap_or(f64::NAN), 4),
        list(&mut nearest.iter().copied()),
        format_general(gap, 3)
    );
    Ok(())
}

/// Usage text of `--help`: the first sentence of the file header and the lesson options with their defaults.
const HELP_USAGE: &str = "Replay four population searches in the population progress views, stage by stage.\n\n\
     --max-iterations N            Iteration limit of every search, positive (default 12)\n\
     --seed N                      Seed of every search, a nonnegative integer (default 5)";

/// Read the process arguments: the run options, `--max-iterations N`, and `--seed N`.
///
/// Output: the run options (no folder yet), the positive iteration limit, and the seed; `None` after
/// `--help` or `-h`, which prints the options and starts no run. Errors: an input error for an unknown
/// option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, usize, u64)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let (mut max_iterations, mut seed) = (12, 5);
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!("{}", run.help_text(HELP_USAGE));
            return Ok(None);
        }
        let text = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--max-iterations" => {
                max_iterations =
                    text.parse::<usize>()
                        .ok()
                        .filter(|n| *n >= 1)
                        .ok_or_else(|| {
                            DesignOptError::InvalidInput(format!(
                                "--max-iterations requires a positive integer, not {text}"
                            ))
                        })?;
            }
            "--seed" => {
                seed = text.parse::<u64>().map_err(|_| {
                    DesignOptError::InvalidInput(format!(
                        "--seed requires a nonnegative integer, not {text}"
                    ))
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --max-iterations and --seed, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, max_iterations, seed)))
}

/// Run four population searches and replay them in six progress views.
///
/// The lesson returns a numerical error when a search does not record exactly `max_iterations`
/// iterations.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, max_iterations, seed)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    // No population tolerance disables the convergence test, so every search runs its limit. The
    // default history keeps every population and the algorithm details of the stage views.
    let population = PopulationOptions {
        population_size: POPULATION_SIZE,
        max_iterations,
        population_tolerance: None,
        convergence_tolerance: None,
        ..PopulationOptions::default()
    };
    let genetic_options = GeneticAlgorithmOptions {
        population: population.clone(),
        ..GeneticAlgorithmOptions::default()
    };
    let evolution_options = DifferentialEvolutionOptions {
        population: population.clone(),
        ..DifferentialEvolutionOptions::default()
    };
    let swarm_options = ParticleSwarmOptions {
        population,
        ..ParticleSwarmOptions::default()
    };
    genetic_options.validate()?;
    evolution_options.validate()?;
    swarm_options.validate()?;
    let out = run.start()?;
    let plane = DesignBox::new(array![-4.0, -4.0], array![4.0, 4.0])?;
    let cube = DesignBox::new(array![-2.0, -2.0, -2.0], array![2.0, 2.0, 2.0])?;
    let minima: Vec<&[f64]> = HIMMELBLAU_MINIMA.iter().map(|m| m.as_slice()).collect();
    let mut objective = himmelblau;
    let genetic = genetic_algorithm(
        &mut objective,
        &plane,
        None,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &genetic_options,
        None,
    )?;
    print_search(&out, "Genetic algorithm on Himmelblau", &genetic, &minima)?;
    let evolution = differential_evolution(
        &mut objective,
        &plane,
        None,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &evolution_options,
        None,
    )?;
    print_search(
        &out,
        "Differential evolution on Himmelblau",
        &evolution,
        &minima,
    )?;
    let swarm = particle_swarm(
        &mut objective,
        &plane,
        None,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &swarm_options,
        None,
    )?;
    print_search(&out, "Particle swarm on Himmelblau", &swarm, &minima)?;
    let mut sphere_objective = sphere;
    let evolution_3d = differential_evolution(
        &mut sphere_objective,
        &cube,
        None,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &evolution_options,
        None,
    )?;
    print_search(
        &out,
        "Differential evolution on the sphere",
        &evolution_3d,
        &[SPHERE_CENTER.as_slice()],
    )?;
    let short: Vec<&str> = [
        ("genetic algorithm", &genetic),
        ("differential evolution", &evolution),
        ("particle swarm", &swarm),
        ("differential evolution on the sphere", &evolution_3d),
    ]
    .into_iter()
    .filter(|(_, result)| result.n_iterations != max_iterations)
    .map(|(name, _)| name)
    .collect();
    if !short.is_empty() {
        say!(
            out,
            "Check failed: {} did not record {max_iterations} iterations.",
            short.join(", ")
        );
    }

    if out.folder().is_some() {
        // The progress views keep their panel size: the panel count sets the frame.
        let [width, height] = PANEL_SIZE;
        let plot = PlotOptions {
            width,
            height,
            ..PlotOptions::default()
        };
        let animation = AnimationOptions {
            slider_label: "generation".into(),
            ..AnimationOptions::default()
        };
        // Views 1 to 3: the stage views, each with one contour grid of the Himmelblau function.
        for (name, result) in [
            ("genetic_algorithm_progress", &genetic),
            ("differential_evolution_progress", &evolution),
            ("particle_swarm_progress", &swarm),
        ] {
            let view = population_stage_view(
                result,
                &plane,
                Some(&mut objective),
                &PopulationStageFigureOptions::default(),
            )?;
            out.write_svg(&format!("{name}.svg"), &view.svg(None, &plot)?)?;
            save_frames(&out, name, view.frame_count(), &animation, |k| {
                view.svg(Some(k), &plot)
            })?;
        }
        // The contours of the Himmelblau function on the default 100 by 100 grid of the box, at ten
        // value quantiles, outside the solver counts.
        let grid = objective_landscape(
            plane.lower().view(),
            0,
            1,
            (-4.0, 4.0),
            (-4.0, 4.0),
            plane.lower().view(),
            plane.upper().view(),
            &LandscapeOptions::default(),
            |rows: ArrayView2<'_, f64>| rows.rows().into_iter().map(himmelblau).collect(),
        )?;
        let levels = grid.quantile_levels(10).ok_or_else(|| {
            DesignOptError::InvalidInput("the objective landscape gives no contour levels".into())
        })?;
        let contour = grid.contours(&levels, &FieldLimits::default())?;
        // View 4: the algorithm-independent current and next population of the swarm.
        let frames = population_frames(&swarm)?;
        let initial = swarm.initial_population.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("the swarm retained no initial population".into())
        })?;
        let population_data = PopulationProgressData {
            frames: &frames,
            initial_population: initial.points.view(),
            lower: plane.lower().view(),
            upper: plane.upper().view(),
            method: "Particle swarm",
            contour: Some(&contour),
        };
        let population_options = PopulationProgressOptions::default();
        out.write_svg(
            "population_progress.svg",
            &population_progress_svg(&population_data, None, &population_options, &plot)?,
        )?;
        save_frames(
            &out,
            "population_progress",
            population_data.frame_count(),
            &animation,
            |k| population_progress_svg(&population_data, Some(k), &population_options, &plot),
        )?;
        // Views 5 and 6: the population on the contours beside the best-objective history.
        let objective_options = ObjectiveProgressOptions {
            algorithm: Some("Differential evolution".into()),
            ..ObjectiveProgressOptions::default()
        };
        let pairs = [PairContour {
            pair: [0, 1],
            contour: &contour,
        }];
        for (name, result, bounds, contours) in [
            (
                "objective_progress_2d",
                &evolution,
                &plane,
                pairs.as_slice(),
            ),
            ("objective_progress_3d", &evolution_3d, &cube, &[][..]),
        ] {
            let replay = objective_replay(result)?;
            let data = replay.data(bounds.lower().view(), bounds.upper().view(), contours);
            out.write_svg(
                &format!("{name}.svg"),
                &objective_progress_svg(&data, None, &objective_options, &plot)?,
            )?;
            save_frames(&out, name, data.frame_count(), &animation, |k| {
                objective_progress_svg(&data, Some(k), &objective_options, &plot)
            })?;
        }
    }
    out.finish()?;
    if short.is_empty() {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "these searches did not record {max_iterations} iterations: {}",
            short.join(", ")
        )))
    }
}
