//! Run three point optimizations, draw their progress views, and open the figure index.
//!
//! Run `cargo run -p designopt-plotting --example point_progress_gallery` from any folder.
//! The example runs conjugate gradients on `f(x) = (x1 - 1)^2 + 10 (x2 + 0.5)^2` in `[-2, 2]^2`
//! from `(-1.5, 1.5)`, sequential quadratic programming on the same objective with the inequality
//! `x1 + x2 - 0.5 <= 0`, and differential evolution on the Himmelblau function
//! `(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` in `[-5, 5]^2` (generator `ChaCha8Rng`, seed 0). It
//! evaluates each objective background once with `objective_landscape`, which checks the grid size
//! before the first call, and reuses the prepared grid in every view. It converts the retained
//! solver records into the plain data records of the plotting crate, which is the step that every
//! caller makes. It writes each view as a static SVG file and as a frame sequence into the new run
//! folder `RESULTS/point_progress_gallery/YYYY-MM-DD_HH-MM-SS` below the current folder (UTC). It
//! then writes `index.html`, which plays each frame sequence with a slider, and opens it in the
//! default viewer. With `--features gif-export`, it also writes `gradient_progress.gif`.
//!
//! Options: `--output DIRECTORY` uses DIRECTORY instead of `RESULTS` as the parent of the run folder.
//! `--no-show` saves the figures and the index without opening the viewer.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::PathBuf;

use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, ConstraintSlice,
    DesignOptError, FieldLimits, GradientProgressData, GradientProgressOptions, GradientStep,
    LandscapeOptions, LineSearchTrace, LineSearchTrial, ObjectiveProgressData,
    ObjectiveProgressOptions, PairContour, PlotOptions, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, Result, check_landscape_budget, constraint_progress_svg,
    design_limits, gradient_progress_svg, line_search_progress_svg, objective_landscape,
    objective_progress_svg, population_progress_svg,
};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SequentialOptions,
    sequential_quadratic_programming,
};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, conjugate_gradient};
use designopt_point::population::{
    DifferentialEvolutionOptions, PopulationDetails, PopulationOptions, differential_evolution,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Read `--output DIRECTORY` and `--no-show` from `arguments` (the process arguments without the
/// program name). Return the parent of the run folder (default `RESULTS`) and whether to open the
/// figure index. Return an input error for an unknown argument, a repeated `--output`, or a missing
/// directory.
fn parse_arguments(arguments: impl IntoIterator<Item = OsString>) -> Result<(PathBuf, bool)> {
    let mut parent = None;
    let mut show = true;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        if argument == "--output" && parent.is_none() {
            let directory = arguments.next().ok_or_else(|| {
                DesignOptError::InvalidInput("--output requires a directory".into())
            })?;
            if directory.to_string_lossy().starts_with("--") {
                return Err(DesignOptError::InvalidInput(format!(
                    "--output requires a directory, not the option {directory:?}"
                )));
            }
            parent = Some(PathBuf::from(directory));
        } else if argument == "--no-show" {
            show = false;
        } else {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown or repeated argument {argument:?}; use --output DIRECTORY or --no-show"
            )));
        }
    }
    Ok((parent.unwrap_or_else(|| PathBuf::from("RESULTS")), show))
}

/// Return the objective `(x1 - 1)^2 + 10 (x2 + 0.5)^2` of one design.
fn quadratic(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 10.0 * (x[1] + 0.5).powi(2)
}

/// Return the Himmelblau function `(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` of one design; it has
/// four minima of value 0 in `[-5, 5]^2`.
fn himmelblau(x: ArrayView1<'_, f64>) -> f64 {
    (x[0].powi(2) + x[1] - 11.0).powi(2) + (x[0] + x[1].powi(2) - 7.0).powi(2)
}

/// Return one value of `scalar` per row of `designs`: the batch form that `objective_landscape`
/// calls.
fn batch_values(
    designs: ArrayView2<'_, f64>,
    scalar: fn(ArrayView1<'_, f64>) -> f64,
) -> Array1<f64> {
    designs.rows().into_iter().map(scalar).collect()
}

/// Return a scalar field `values[row, column] = field(x[column], y[row])` on the grid.
fn grid(x: &[f64], y: &[f64], field: impl Fn(f64, f64) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((y.len(), x.len()), |(row, column)| field(x[column], y[row]))
}

/// Run both optimizations, write the static views, the frame sequences, the optional GIF file, and
/// the figure index, and open the index unless `--no-show`.
fn main() -> Result<()> {
    let (parent, show) = parse_arguments(std::env::args_os().skip(1))?;
    let output = create_run_folder(&parent, env!("CARGO_BIN_NAME"))?;
    println!("Run folder: {}", output.display());
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let start = array![-1.5, 1.5];
    let plot = PlotOptions::default();
    let animation = AnimationOptions::default();

    // Background: the objective on a grid of the display limits of the bounds, evaluated once and
    // reused by the gradient, objective, and constraint views. objective_landscape checks the grid
    // size against the cap before its first call; the levels sit at ten value quantiles, as in
    // DesignOptPy.
    let landscape = LandscapeOptions {
        resolution: 41,
        ..LandscapeOptions::default()
    };
    let limits = |k: usize| design_limits(bounds.lower()[k], bounds.upper()[k], &[start[k]], true);
    let quadratic_grid = objective_landscape(
        start.view(),
        0,
        1,
        limits(0)?,
        limits(1)?,
        bounds.lower().view(),
        bounds.upper().view(),
        &landscape,
        |designs| Ok(batch_values(designs, quadratic)),
    )?;
    let levels = quadratic_grid
        .quantile_levels(10)
        .unwrap_or_else(|| vec![0.5, 2.0, 5.0, 10.0, 20.0, 40.0]);
    let contour = quadratic_grid.contours(&levels, &FieldLimits::default())?;
    let (x, y) = (&quadratic_grid.x, &quadratic_grid.y);

    // Conjugate gradients with retained steps, derivatives, and line searches.
    let mut objective = |point: ArrayView1<'_, f64>| Ok(quadratic(point));
    let local = LocalOptions {
        retain_history: true,
        retain_derivatives: true,
        retain_line_search: true,
        ..LocalOptions::default()
    };
    let gradient_run = conjugate_gradient(
        &mut objective,
        start.view(),
        &bounds,
        &local,
        GradientCallbacks::default(),
        None,
    )?;
    println!(
        "Conjugate gradients: {} iterations, status {}",
        gradient_run.n_iterations,
        gradient_run.status.as_str()
    );
    // Conversion: one step per retained record; a record without vectors cannot be drawn.
    let steps = gradient_run
        .history
        .iter()
        .map(
            |record| match (&record.gradient, &record.search_direction) {
                (Some(gradient), Some(direction)) => Ok(GradientStep {
                    iteration: record.iteration,
                    starting_point: record.starting_point.view(),
                    point: record.point.view(),
                    gradient: gradient.view(),
                    search_direction: direction.view(),
                }),
                _ => Err(DesignOptError::InvalidInput(
                    "gradient and search_direction evidence was not retained for this plot".into(),
                )),
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let gradient_data = GradientProgressData {
        initial_point: gradient_run.initial_point.view(),
        steps: &steps,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        contour: Some(&contour),
    };
    let gradient_options = GradientProgressOptions::default();
    gradient_progress_svg(&gradient_data, None, &gradient_options, &plot)?
        .write(output.join("gradient_progress.svg"))?;
    write_frame_sequence(
        &output,
        "gradient_progress",
        gradient_data.frame_count(),
        &AnimationOptions {
            title: "Conjugate gradient progress".into(),
            ..animation.clone()
        },
        |k| gradient_progress_svg(&gradient_data, Some(k), &gradient_options, &plot),
    )?;
    #[cfg(feature = "gif-export")]
    {
        let summary = designopt_plotting::animation::write_gif(
            output.join("gradient_progress.gif"),
            gradient_data.frame_count(),
            animation.frames_per_second,
            &designopt_plotting::animation::GifOptions {
                scale: 0.6,
                ..Default::default()
            },
            |k| gradient_progress_svg(&gradient_data, Some(k), &gradient_options, &plot),
        )?;
        println!(
            "GIF file: {} frames, {} font faces",
            summary.frame_count, summary.font_faces
        );
    }

    // Line search of the first step: trials, and the objective along its search direction.
    let first = &gradient_run.history[0];
    let search = first.line_search.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("the first step has no retained line search".into())
    })?;
    let trials: Vec<LineSearchTrial<'_>> = search
        .history
        .iter()
        .map(|trial| LineSearchTrial {
            step_size: trial.step_size,
            objective_value: trial.objective_value,
            phase: trial.phase.as_str(),
        })
        .collect();
    let trace = LineSearchTrace {
        iteration: first.iteration,
        trials: &trials,
        search_step_size: search.step_size,
        design_step_size: first.step_size,
        converged: search.converged,
        selected_objective_value: first.objective_value,
    };
    let direction = first.search_direction.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("the first step has no retained search direction".into())
    })?;
    let curve: Vec<f64> = trace
        .curve_step_sizes(100)?
        .iter()
        .map(|&alpha| quadratic((&first.starting_point + &(direction * alpha)).view()))
        .collect();
    line_search_progress_svg(&trace, Some(&curve), None, &plot)?
        .write(output.join("line_search_progress.svg"))?;
    write_frame_sequence(
        &output,
        "line_search_progress",
        trace.frame_count(),
        &AnimationOptions {
            slider_label: "trial".into(),
            ..animation.clone()
        },
        |k| line_search_progress_svg(&trace, Some(&curve), Some(k), &plot),
    )?;

    // Objective progress of the gradient path, with the objective contour of its only pair.
    let rows: Vec<ArrayView1<'_, f64>> = std::iter::once(gradient_run.initial_point.view())
        .chain(
            gradient_run
                .history
                .iter()
                .map(|record| record.point.view()),
        )
        .collect();
    let path = Array2::from_shape_fn((rows.len(), 2), |(r, c)| rows[r][c]);
    let iterations: Vec<usize> = std::iter::once(0)
        .chain(gradient_run.history.iter().map(|record| record.iteration))
        .collect();
    let values: Vec<f64> =
        std::iter::once(gradient_run.initial_objective_value.unwrap_or(f64::NAN))
            .chain(
                gradient_run
                    .history
                    .iter()
                    .map(|record| record.objective_value),
            )
            .collect();
    let pair_contours = [PairContour {
        pair: [0, 1],
        contour: &contour,
    }];
    let objective_data = ObjectiveProgressData {
        path: path.view(),
        iterations: &iterations,
        objective: &values,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        populations: None,
        contours: &pair_contours,
    };
    let objective_options = ObjectiveProgressOptions {
        algorithm: Some("Conjugate gradient".into()),
        ..ObjectiveProgressOptions::default()
    };
    objective_progress_svg(&objective_data, None, &objective_options, &plot)?
        .write(output.join("objective_progress.svg"))?;
    write_frame_sequence(
        &output,
        "objective_progress",
        objective_data.frame_count(),
        &animation,
        |k| objective_progress_svg(&objective_data, Some(k), &objective_options, &plot),
    )?;

    // Sequential quadratic programming with the inequality x1 + x2 - 0.5 <= 0.
    let residual = |x: ArrayView1<'_, f64>| x[0] + x[1] - 0.5;
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![residual(x)], array![]);
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(quadratic(point));
    let constrained_run = sequential_quadratic_programming(
        &mut objective,
        start.view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    println!(
        "Sequential quadratic programming: {} iterations, feasible {:?}",
        constrained_run.n_iterations, constrained_run.feasible
    );
    // Conversion: the start, then one row per record; one caller evaluation of the constraints
    // at the start gives the record of path row 0.
    let mut points = vec![start.clone()];
    let mut iterations = vec![0];
    let mut values = vec![quadratic(start.view())];
    let start_residuals = ConstraintResiduals::new(array![residual(start.view())], array![])?;
    let mut records = vec![ConstraintRecord {
        path_row: 0,
        violation: start_residuals.violation(),
        feasible: start_residuals.feasible(&tolerances)?,
    }];
    for record in &constrained_run.history {
        points.push(record.point.clone());
        iterations.push(record.iteration);
        values.push(record.objective_value);
        records.push(ConstraintRecord {
            path_row: points.len() - 1,
            violation: record.constraint_violation,
            feasible: record.constraints.feasible(&tolerances)?,
        });
    }
    let path = Array2::from_shape_fn((points.len(), 2), |(r, c)| points[r][c]);
    // The constraint boundaries evaluate the constraints on the grid points of the prepared
    // landscape: one more grid, checked against the cap before its evaluation.
    check_landscape_budget(1, &landscape)?;
    let inequality = [grid(x, y, |a, b| a + b - 0.5)];
    let inequality_views = [inequality[0].view()];
    let slice = ConstraintSlice {
        x,
        y,
        inequality: &inequality_views,
        equality: &[],
    };
    let constraint_data = ConstraintProgressData {
        path: path.view(),
        iterations: &iterations,
        objective: &values,
        records: &records,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        tolerance: Some(1e-6),
        contour: Some(&contour),
        constraints: Some(&slice),
    };
    let constraint_options = ConstraintProgressOptions {
        optimization_method: Some("Sequential quadratic programming".into()),
        ..ConstraintProgressOptions::default()
    };
    constraint_progress_svg(&constraint_data, None, &constraint_options, &plot)?
        .write(output.join("constraint_progress.svg"))?;
    write_frame_sequence(
        &output,
        "constraint_progress",
        constraint_data.frame_count(),
        &animation,
        |k| constraint_progress_svg(&constraint_data, Some(k), &constraint_options, &plot),
    )?;

    // Differential evolution on the Himmelblau function, with retained populations and the
    // default history (every generation with its population and its starting population).
    let wide = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(himmelblau(point));
    let evolution_options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            retain_populations: true,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let population_run = differential_evolution(
        &mut objective,
        &wide.finite_box()?,
        None,
        &mut ChaCha8Rng::seed_from_u64(0),
        &evolution_options,
        None,
    )?;
    println!(
        "Differential evolution: {} generations, status {}",
        population_run.n_iterations,
        population_run.status.as_str()
    );
    // Conversion with the DesignOptPy start rule: the starting population of the record, else the
    // initial population for generation 1, else the population of the preceding retained record
    // when it is the previous generation; a sparse transition without either cannot be drawn.
    let initial = population_run.initial_population.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the run did not retain its initial population: set retain_populations".into(),
        )
    })?;
    let mut frames: Vec<PopulationFrame<'_>> = Vec::new();
    for (index, record) in population_run.history.iter().enumerate() {
        let next = record.population.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("generation populations were not retained".into())
        })?;
        let current = match &record.details {
            Some(
                PopulationDetails::DifferentialEvolution {
                    starting_population,
                    ..
                }
                | PopulationDetails::ParticleSwarm {
                    starting_population,
                    ..
                }
                | PopulationDetails::Genetic {
                    starting_population,
                    ..
                },
            ) => starting_population.view(),
            _ if record.iteration == 1 => initial.points.view(),
            _ => match index.checked_sub(1).map(|i| &population_run.history[i]) {
                Some(previous) if previous.iteration + 1 == record.iteration => previous
                    .population
                    .as_ref()
                    .map(|p| p.points.view())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "generation populations were not retained".into(),
                        )
                    })?,
                _ => {
                    return Err(DesignOptError::InvalidInput(
                        "starting_population is required to plot a sparse population transition"
                            .into(),
                    ));
                }
            },
        };
        frames.push(PopulationFrame {
            iteration: record.iteration,
            current,
            next: next.points.view(),
        });
    }
    // Background of the one panel of a two-variable problem, with six quantile levels.
    let himmelblau_grid = objective_landscape(
        initial.points.row(0),
        0,
        1,
        (-5.0, 5.0),
        (-5.0, 5.0),
        wide.lower().view(),
        wide.upper().view(),
        &landscape,
        |designs| Ok(batch_values(designs, himmelblau)),
    )?;
    let levels = himmelblau_grid
        .quantile_levels(6)
        .unwrap_or_else(|| vec![10.0, 50.0, 100.0, 200.0]);
    let population_contour = himmelblau_grid.contours(&levels, &FieldLimits::default())?;
    let population_data = PopulationProgressData {
        frames: &frames,
        initial_population: initial.points.view(),
        lower: wide.lower().view(),
        upper: wide.upper().view(),
        method: "Differential evolution",
        contour: Some(&population_contour),
    };
    let population_options = PopulationProgressOptions::default();
    population_progress_svg(&population_data, None, &population_options, &plot)?
        .write(output.join("population_progress.svg"))?;
    write_frame_sequence(
        &output,
        "population_progress",
        population_data.frame_count(),
        &AnimationOptions {
            slider_label: "generation".into(),
            ..animation.clone()
        },
        |k| population_progress_svg(&population_data, Some(k), &population_options, &plot),
    )?;

    // The index page shows the static views and plays each frame sequence with a slider.
    if let Some(index) = write_gallery_index(&output, "Point optimization progress")? {
        println!("Figure index: {}", index.display());
        if show && let Err(error) = open_in_default_viewer(&index) {
            println!(
                "Note: the figure index did not open ({error}). Open the file above manually."
            );
        }
    }
    Ok(())
}
