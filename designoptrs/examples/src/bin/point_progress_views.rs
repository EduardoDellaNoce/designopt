//! Replay three point searches in the progress views: gradients, line search, and constraints.
//! From `designoptrs`: `cargo run -p designopt-examples --bin point_progress_views`.
//! A plain run saves its console lines and four views in a new run folder below `RESULTS`, then opens
//! the figure index: `gradient_progress.svg`, `line_search_progress.svg`, `constraint_progress.svg`, and
//! `scalarized_objectives.svg`. The first three views also get a numbered frame sequence of the same
//! name, which the figure index plays with a slider, one frame per saved iteration (per trial for the
//! line search). Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! The lesson runs three searches with retained records:
//!
//! 1. Steepest descent on the Rosenbrock function `(1 - x1)^2 + 100 (x2 - x1^2)^2` from `[-1.2, 1]` in
//!    `[-2, 2]^2`. The minimum is `[1, 1]` with the value 0.
//! 2. Sequential quadratic programming (SQP) on `(x1 - 2)^2 + (x2 - 1)^2` with `x1 + x2 <= 2` from
//!    `[0, 0]` in `[-1, 3]^2`. The unconstrained minimum `[2, 1]` violates the constraint, so the
//!    constrained minimum `[1.5, 0.5]` lies on the boundary.
//! 3. Steepest descent on the sum of the two objectives `(x1 - 1)^2 + x2^2` and `x1^2 + (x2 - 1)^2` from
//!    `[1.5, -1]` in `[-2, 2]^2`; the sum is minimal at `[0.5, 0.5]`.
//!
//! The views: (1) gradient progress of run 1, the gradient and the search direction at each iterate and
//! the design path on the objective contours; (2) line-search progress of the first line search of
//! run 1, the trial step lengths, their objective values, and the accepted step; (3) constraint progress
//! of run 2, the objective contours, the constraint boundary, and the path to the constrained minimum;
//! (4) scalarized objectives of run 3, each objective column along the path while their sum decreases.
//!
//! Theory: a gradient method moves along a direction built from the gradient. A line search chooses the
//! step length along that direction, and its trials show how the step was accepted. A constrained method
//! must respect `c(x) <= 0`; when the unconstrained minimum is infeasible, its path ends on the boundary
//! `c(x) = 0`. The views replay the saved records of each search, converted by
//! `designopt_examples::progress_views`. Only the backgrounds evaluate the models again, outside the
//! solver counts: the objective landscapes (100 by 100 grids), the constraint grid, the line profile,
//! and, for view 4, the two objective columns at each recorded design, because the scalar search
//! records only their sum. The other line searches are reachable through `line_search_replay` of any
//! record of `history`.
//!
//! Options (checked before the run folder opens): `--max-iterations N` (a positive integer, default 15),
//! the iteration limit of every search. `--help` lists the options. The lesson returns an error when the
//! SQP design is not within `1e-6` of `[1.5, 0.5]`. "Feasible" in this lesson refers to the constraints and
//! bounds of the optimization problems only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::progress_views::{
    constraint_replay, gradient_steps, line_search_replay, save_frames,
};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, say};
use designopt_plotting::animation::AnimationOptions;
use designopt_plotting::{
    ConstraintProgressOptions, ConstraintSlice, FieldLimits, FigureOptions, GradientProgressData,
    GradientProgressOptions, LandscapeGrid, LandscapeOptions, ObjectiveBackground,
    ScalarizedObjectiveData, ScalarizedObjectivePlotOptions, check_landscape_budget,
    constraint_progress_svg, design_limits, gradient_progress_svg, line_search_progress_svg,
    objective_landscape, scalarized_objectives_svg,
};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedOptions, ConstraintResiduals, NonlinearConstraints, SqpOptions,
    sequential_quadratic_programming,
};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

/// Return the Rosenbrock function `(1 - x1)^2 + 100 (x2 - x1^2)^2` at one design.
fn rosenbrock(x: ArrayView1<'_, f64>) -> f64 {
    let valley = x[1] - x[0] * x[0];
    (1.0 - x[0]) * (1.0 - x[0]) + 100.0 * valley * valley
}

/// Return the shifted bowl `(x1 - 2)^2 + (x2 - 1)^2` at one design; the unconstrained minimum is
/// `[2, 1]`.
fn shifted_bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 1.0) * (x[1] - 1.0)
}

/// Return the inequality residual `x1 + x2 - 2` at one design (feasible at or below zero).
fn sum_at_most_two(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![x[0] + x[1] - 2.0], Array1::zeros(0))
}

/// Return the two objective columns `[(x1 - 1)^2 + x2^2, x1^2 + (x2 - 1)^2]` at one design; their sum
/// is minimal at `[0.5, 0.5]`.
fn two_distances(x: ArrayView1<'_, f64>) -> [f64; 2] {
    [
        (x[0] - 1.0) * (x[0] - 1.0) + x[1] * x[1],
        x[0] * x[0] + (x[1] - 1.0) * (x[1] - 1.0),
    ]
}

/// Return the objective landscape of `scalar` over the display limits of the bounds (the bounds
/// themselves, finite here) on the default 100 by 100 grid, evaluated once outside the solver counts.
///
/// Inputs: the bounds, the recorded designs (for the display-limit rule), and the scalar. Errors:
/// those of `design_limits` and `objective_landscape`.
fn landscape(
    bounds: &PointBounds,
    path: ArrayView2<'_, f64>,
    scalar: fn(ArrayView1<'_, f64>) -> f64,
) -> Result<LandscapeGrid> {
    let limits = |k: usize| {
        design_limits(
            bounds.lower()[k],
            bounds.upper()[k],
            &path.column(k).to_vec(),
            true,
        )
    };
    objective_landscape(
        path.row(0),
        0,
        1,
        limits(0)?,
        limits(1)?,
        bounds.lower().view(),
        bounds.upper().view(),
        &LandscapeOptions::default(),
        |rows: ArrayView2<'_, f64>| Ok(rows.rows().into_iter().map(scalar).collect()),
    )
}

/// Return the objective background of a landscape: contour bands and lines at ten value quantiles.
///
/// Errors: `InvalidInput` when the landscape gives no levels (no finite value); the errors of
/// `LandscapeGrid::background`.
fn background(grid: &LandscapeGrid) -> Result<ObjectiveBackground> {
    let levels = grid.quantile_levels(10).ok_or_else(|| {
        DesignOptError::InvalidInput("the objective landscape gives no contour levels".into())
    })?;
    grid.background(&levels, &FieldLimits::default())
}

/// Print the status, iteration count, final design (six significant digits), and reference of one
/// search.
fn search_line(
    name: &str,
    status: &str,
    iterations: usize,
    point: ArrayView1<'_, f64>,
    reference: &str,
) -> String {
    let design: Vec<String> = point.iter().map(|&v| format_general(v, 6)).collect();
    format!(
        "{name}: status {status}; iterations {iterations}; final design [{}]; reference {reference}",
        design.join(", ")
    )
}

/// Usage text of `--help`: the first sentence of the file header and the lesson option with its default.
const HELP_USAGE: &str = "Replay three point searches in the progress views: gradients, line search, and constraints.\n\n\
     --max-iterations N            Iteration limit of every search, positive (default 15)";

/// Read the process arguments: the run options and `--max-iterations N`.
///
/// Output: the run options (no folder yet) and the positive iteration limit; `None` after `--help` or
/// `-h`, which prints the options and starts no run. Errors: an input error for an unknown option, a
/// missing value, or a limit that is not a positive integer.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, usize)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut max_iterations = 15;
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
        if flag != "--max-iterations" {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown option {flag}; the lesson option is --max-iterations, and the run options are {}",
                run.accepted_options()
            )));
        }
        let text = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        max_iterations = text
            .parse::<usize>()
            .ok()
            .filter(|n| *n >= 1)
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "--max-iterations requires a positive integer, not {text}"
                ))
            })?;
    }
    Ok(Some((run, max_iterations)))
}

/// Run three point searches, print what each view teaches, and replay the searches in four views.
///
/// The lesson returns a numerical error when the SQP design is not within `1e-6` of `[1.5, 0.5]`.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, max_iterations)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    // The views need the retained records, derivatives, and line searches (the defaults).
    let local = LocalOptions {
        max_iterations,
        retain_history: true,
        retain_derivatives: true,
        retain_line_search: true,
        ..Default::default()
    };
    let sequential = SqpOptions {
        common: ConstrainedOptions {
            max_iterations,
            ..SqpOptions::default().common
        },
        ..SqpOptions::default()
    };
    local.validate()?;
    sequential.validate()?;
    let out = run.start()?;

    let square = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let descent = steepest_descent(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(rosenbrock(x)) },
        array![-1.2, 1.0].view(),
        &square,
        &local,
        GradientCallbacks::default(),
    )?;
    say!(
        out,
        "{}",
        search_line(
            "Steepest descent on Rosenbrock",
            descent.status.as_str(),
            descent.n_iterations,
            descent.point.view(),
            "[1, 1]"
        )
    );
    let wide = PointBounds::new(array![-1.0, -1.0], array![3.0, 3.0])?;
    let sqp_start = array![0.0, 0.0];
    let mut residuals = sum_at_most_two;
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let sqp = sequential_quadratic_programming(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(shifted_bowl(x)) },
        sqp_start.view(),
        &wide,
        &mut constraints,
        &sequential,
        None,
    )?;
    let tolerances = constraints.tolerances.clone();
    say!(
        out,
        "{}",
        search_line(
            "SQP with x1 + x2 <= 2",
            sqp.status.as_str(),
            sqp.n_iterations,
            sqp.point.view(),
            "[1.5, 0.5] on the boundary"
        )
    );
    let summed = steepest_descent(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> {
            let [first, second] = two_distances(x);
            Ok(first + second)
        },
        array![1.5, -1.0].view(),
        &square,
        &local,
        GradientCallbacks::default(),
    )?;
    say!(
        out,
        "{}",
        search_line(
            "Steepest descent on the summed objectives",
            summed.status.as_str(),
            summed.n_iterations,
            summed.point.view(),
            "[0.5, 0.5]"
        )
    );
    say!(
        out,
        "Gradient progress: each arrow pair shows the gradient and the search direction at an iterate; steepest descent moves against the gradient."
    );
    say!(
        out,
        "Line-search progress: the trial step lengths of the first line search, their objective values, and the accepted step."
    );
    say!(
        out,
        "Constraint progress: the unconstrained minimum [2, 1] violates x1 + x2 <= 2, so the SQP path ends on the boundary."
    );
    say!(
        out,
        "Scalarized objectives: each objective column along the path while their sum decreases to its minimum at [0.5, 0.5]."
    );
    let distance = ((sqp.point[0] - 1.5).powi(2) + (sqp.point[1] - 0.5).powi(2)).sqrt();
    let reached = distance <= 1e-6;
    if !reached {
        say!(
            out,
            "Check failed: the SQP design lies {} from [1.5, 0.5], more than 1e-6.",
            format_general(distance, 3)
        );
    }

    if out.folder().is_some() {
        // The views take this size per panel, with their own height or width where noted.
        let [width, height] = PANEL_SIZE;
        let plot = FigureOptions {
            width,
            height,
            ..FigureOptions::default()
        };
        // View 1: gradient progress of steepest descent on the Rosenbrock contours.
        let steps = gradient_steps(&descent)?;
        let path = descent.trajectory().points;
        let grid = landscape(&square, path.view(), rosenbrock)?;
        let contour = background(&grid)?;
        let gradient_data = GradientProgressData {
            initial_point: descent.initial_point.view(),
            steps: &steps,
            lower: square.lower().view(),
            upper: square.upper().view(),
            contour: Some(&contour),
        };
        let gradient_options = GradientProgressOptions {
            optimization_method: "Steepest descent".into(),
            ..GradientProgressOptions::default()
        };
        // The two panels of the gradient view, each with its notes and legend, share the column
        // width; the height gives their data areas room below the legends.
        let gradient_plot = FigureOptions {
            width: 640,
            height: 600,
            ..plot.clone()
        };
        out.write_svg(
            "gradient_progress.svg",
            &gradient_progress_svg(&gradient_data, None, &gradient_options, &gradient_plot)?,
        )?;
        save_frames(
            &out,
            "gradient_progress",
            gradient_data.frame_count(),
            &AnimationOptions {
                title: "Steepest descent gradient progress".into(),
                ..AnimationOptions::default()
            },
            |k| gradient_progress_svg(&gradient_data, Some(k), &gradient_options, &gradient_plot),
        )?;

        // View 2: the first line search, with the objective along its search direction.
        let first = descent.history.first().ok_or_else(|| {
            DesignOptError::InvalidInput("steepest descent retained no record".into())
        })?;
        let replay = line_search_replay(first)?;
        let trace = replay.trace();
        let direction = first.search_direction.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("the first record holds no search direction".into())
        })?;
        // The profile evaluates the objective at 100 steps, outside the solver counts.
        let curve: Vec<f64> = trace
            .curve_step_sizes(100)?
            .iter()
            .map(|&alpha| rosenbrock((&first.starting_point + &(direction * alpha)).view()))
            .collect();
        // A golden landscape of 6.4 by 3.96 inches, as in DesignOptPy.
        let line_search_plot = FigureOptions {
            height: 396,
            ..plot.clone()
        };
        out.write_svg(
            "line_search_progress.svg",
            &line_search_progress_svg(&trace, Some(&curve), None, &line_search_plot)?,
        )?;
        save_frames(
            &out,
            "line_search_progress",
            trace.frame_count(),
            &AnimationOptions {
                slider_label: "trial".into(),
                title: "First line search of steepest descent".into(),
                ..AnimationOptions::default()
            },
            |k| line_search_progress_svg(&trace, Some(&curve), Some(k), &line_search_plot),
        )?;

        // View 3: constraint progress of SQP, with the boundary from one residual grid.
        let start = sum_at_most_two(sqp_start.view())?;
        let replay = constraint_replay(&sqp, sqp_start.view(), &start, &tolerances)?;
        let grid = landscape(&wide, replay.path.view(), shifted_bowl)?;
        let contour = background(&grid)?;
        // One more grid of the same size: the residuals on the landscape nodes.
        check_landscape_budget(1, &LandscapeOptions::default())?;
        let residual_grid = Array2::from_shape_fn((grid.y.len(), grid.x.len()), |(row, column)| {
            grid.x[column] + grid.y[row] - 2.0
        });
        let inequality = [residual_grid.view()];
        let slice = ConstraintSlice {
            x: &grid.x,
            y: &grid.y,
            inequality: &inequality,
            equality: &[],
        };
        let constraint_data = replay.data(
            wide.lower().view(),
            wide.upper().view(),
            Some(&contour),
            Some(&slice),
        );
        let constraint_options = ConstraintProgressOptions {
            optimization_method: Some("Sequential quadratic programming (SQP)".into()),
            ..ConstraintProgressOptions::default()
        };
        // Two panels of 3.2 inches share the 6.4-inch column width.
        let constraint_plot = FigureOptions {
            width: 320,
            height: 340,
            ..plot.clone()
        };
        out.write_svg(
            "constraint_progress.svg",
            &constraint_progress_svg(
                &constraint_data,
                None,
                &constraint_options,
                &constraint_plot,
            )?,
        )?;
        save_frames(
            &out,
            "constraint_progress",
            constraint_data.frame_count(),
            &AnimationOptions {
                title: "Sequential quadratic programming (SQP): constraint progress".into(),
                ..AnimationOptions::default()
            },
            |k| {
                constraint_progress_svg(
                    &constraint_data,
                    Some(k),
                    &constraint_options,
                    &constraint_plot,
                )
            },
        )?;

        // View 4: the two objective columns along the summed search, evaluated at each recorded
        // design (outside the solver counts), with the recorded sums as the scalar.
        let trajectory = summed.trajectory();
        let base = Array2::from_shape_fn((trajectory.points.nrows(), 2), |(row, column)| {
            two_distances(trajectory.points.row(row))[column]
        });
        let scalars: Vec<f64> = trajectory
            .objective_values
            .iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect();
        out.write_svg(
            "scalarized_objectives.svg",
            &scalarized_objectives_svg(
                &ScalarizedObjectiveData {
                    iterations: &trajectory.iterations,
                    base_objectives: base.view(),
                    scalar_objectives: &scalars,
                },
                &ScalarizedObjectivePlotOptions::default(),
                // Smaller panels: the grid has four rows of two panels in the column width, and
                // the figure keeps within the portrait shape (height at most √2 times the width).
                &FigureOptions {
                    width: 320,
                    height: 220,
                    ..plot
                },
            )?,
        )?;
    }
    out.finish()?;
    if reached {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "the SQP design lies {} from the constrained minimum [1.5, 0.5]",
            format_general(distance, 3)
        )))
    }
}
