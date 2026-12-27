//! Write existing result and step views for point optimization lessons.
//! The figures sample the objective outside the solver's evaluation counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::progress_views::line_search_replay;
use crate::progress_views::{ConstraintReplay, constraint_replay};
use crate::{PANEL_SIZE, RunOutput, say};
use designopt_core::{DesignOptError, Result};
use designopt_plotting::{
    AxesOptions, DesignHistoryData, FieldLimits, FigureOptions, GradientArrow,
    GradientProgressData, GradientProgressOptions, GradientStep, HistoryLine, HistoryOrder,
    LandscapeData, LandscapeOptions, ObjectiveProgressData, ObjectiveProgressOptions,
    PointHistoryData, PointResultData, PointResultPlotOptions, WolfeTrace, WolfeTrial,
    design_limits, design_variable_summaries_svg, gradient_progress_svg, history_xy_svg,
    line_search_progress_svg, objective_landscape, objective_progress_svg,
    point_optimization_results_svg, wolfe_conditions_svg,
};
use designopt_plotting::{ConstraintProgressOptions, ConstraintSlice, constraint_progress_svg};
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances,
};
use designopt_point::{
    PointBounds,
    gradient_methods::GradientOptimizationResult,
    trajectory::{PointTrajectory, RetainedGradient, RetainedTrajectory},
};
use ndarray::{Array2, ArrayView1, ArrayView2, array};

/// Print the stopping evidence and draw the path, directions and first line search.
///
/// The result must retain every step, derivative and search trial for a smooth objective
/// on a finite two-dimensional box. Missing evidence and export errors propagate to the runner.
pub fn show_run(
    out: &RunOutput,
    name: &str,
    result: &GradientOptimizationResult,
    bounds: &PointBounds,
    cost: fn(ArrayView1<'_, f64>) -> f64,
) -> Result<()> {
    say!(
        out,
        "{} after {} iterations and {} objective calls. Projected gradient norm {:?}",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        result.projected_gradient_norm
    );
    if out.diagnostics() {
        for step in &result.history {
            say!(
                out,
                "Iteration {}   cost {:.8e}   step {:.6}   accepted {}",
                step.iteration,
                step.objective_value,
                step.step_size,
                step.step_accepted
            );
        }
    }
    if out.folder().is_none() {
        return Ok(());
    }
    let directions = result
        .history
        .iter()
        .map(|s| {
            s.search_direction
                .as_ref()
                .map(|d| d.view())
                .ok_or_else(missing)
        })
        .collect::<Result<Vec<_>>>()?;
    show_path(out, name, &result.trajectory(), bounds, cost, &directions)?;
    let first = directions.first().ok_or_else(missing)?;
    let step = &result.history[0];
    let replay = line_search_replay(step)?;
    draw_search(out, "", &replay.trace(), |t| {
        cost((&step.starting_point + &(first * t)).view())
    })?;
    let search = step.line_search.as_ref().ok_or_else(missing)?;
    if search.wolfe_options.is_some() {
        show_wolfe(out, "wolfe.svg", search)?;
    }
    Ok(())
}

fn missing() -> DesignOptError {
    DesignOptError::Numerical(
        "The illustration needs a recorded first step, a line search and a varying cost.".into(),
    )
}

/// Draw the retained Wolfe tests. A missing initial slope or trial yields an error.
pub fn show_wolfe(
    out: &RunOutput,
    file: &str,
    search: &designopt_point::line_search::ScalarLineSearchResult,
) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let options = search.wolfe_options.ok_or_else(missing)?;
    let start = search.history.first().ok_or_else(missing)?;
    let slope = start.directional_derivative.ok_or_else(missing)?;
    let limits = options.limits(
        start.objective_value.ok_or_else(missing)?,
        slope,
        search.acceptance_condition,
    )?;
    let mut trials = Vec::new();
    for row in &search.history {
        trials.push(WolfeTrial {
            step_size: row.step_size,
            objective_value: row.objective_value,
            directional_derivative: row.directional_derivative,
            armijo_change: options.armijo_change(slope, row.step_size)?,
        });
    }
    let trace = WolfeTrace {
        trials: &trials,
        slope_lower: limits.slope_lower,
        slope_upper: limits.slope_upper,
        relaxed_change: limits.relaxed_change,
        acceptance_condition: search.acceptance_condition.map(|a| a.as_str()),
    };
    out.write_svg(
        file,
        &wolfe_conditions_svg(
            &trace,
            &FigureOptions {
                width: PANEL_SIZE[0],
                height: PANEL_SIZE[1],
                ..Default::default()
            },
        )?,
    )
}

/// Plot a retained line search using the actual design step and objective at its endpoint.
///
/// The title identifies the scalar that the line search minimizes. An empty title uses the default.
/// The profile takes the line multiplier. The iteration is the solver record number.
/// Missing trials or invalid plot inputs return an error.
pub fn show_search(
    out: &RunOutput,
    title: &str,
    iteration: usize,
    search: &designopt_point::LineSearchResult,
    selected_step: f64,
    selected_cost: f64,
    profile: impl Fn(f64) -> f64,
) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let trials: Vec<_> = search
        .iterations
        .iter()
        .map(|t| designopt_plotting::LineSearchTrial {
            step_size: t.step_size,
            objective_value: t.objective_value,
            phase: t.phase.as_str(),
        })
        .collect();
    let trace = designopt_plotting::LineSearchTrace {
        iteration,
        trials: &trials,
        search_step_size: search.step_size,
        design_step_size: selected_step,
        converged: search.converged,
        selected_objective_value: selected_cost,
    };
    draw_search(out, title, &trace, profile)
}

/// Plot a measured trial sequence and its objective profile in multiplier coordinates.
///
/// An empty title uses the default. The trace must retain the selected update and the ordered line evaluations.
/// Incomplete traces and invalid plot inputs return an error.
pub fn draw_search(
    out: &RunOutput,
    title: &str,
    trace: &designopt_plotting::LineSearchTrace<'_>,
    profile: impl Fn(f64) -> f64,
) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let curve: Vec<_> = trace
        .curve_step_sizes(100)?
        .into_iter()
        .map(profile)
        .collect();
    out.write_replay(
        "line_search",
        trace.frame_count(),
        trace.frame_count().saturating_sub(1),
        |k| {
            line_search_progress_svg(
                trace,
                Some(&curve),
                Some(k),
                &FigureOptions {
                    title: title.into(),
                    height: 396,
                    width: PANEL_SIZE[0],
                    ..Default::default()
                },
            )
        },
    )?;
    say!(
        out,
        "The line profile uses {} cost evaluations outside the run.",
        curve.len()
    );
    let trial_numbers: Vec<_> = (1..=trace.trials.len()).map(|i| i as f64).collect();
    let steps: Vec<_> = trace.trials.iter().map(|t| t.step_size).collect();
    out.write_svg(
        "trial_order.svg",
        &history_xy_svg(
            &trial_numbers,
            &steps,
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &FigureOptions {
                title: format!("Line search at iteration {}", trace.iteration),
                ..Default::default()
            },
            &AxesOptions {
                x_label: "Record in trial order".into(),
                y_label: "Step multiplier".into(),
                ..Default::default()
            },
        )?,
    )
}

/// Draw a retained path, variable histories and any recorded search directions.
///
/// Each direction corresponds to one step with a retained starting gradient.
/// Pass an empty slice for derivative-free methods. A two-variable cost supplies
/// the dashboard and progress contours. Higher dimensions use path projections.
/// Missing step evidence and invalid plot inputs return an error.
pub fn show_path(
    out: &RunOutput,
    name: &str,
    path: &PointTrajectory,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
    directions: &[ArrayView1<'_, f64>],
) -> Result<()> {
    draw_path(out, "", name, path, bounds, cost, directions, None)
}

/// Save one named path in a lesson that compares several solves.
///
/// Use a distinct filename prefix for each path. The inputs and errors match [`show_path`].
pub fn show_named_path(
    out: &RunOutput,
    prefix: &str,
    name: &str,
    path: &PointTrajectory,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
) -> Result<()> {
    draw_path(out, prefix, name, path, bounds, cost, &[], None)
}

/// Copy the initial design and recorded (iteration, design, cost) rows without renumbering.
///
/// All designs must have the same dimension. The rows contain no gradient or feasibility data.
pub fn recorded_path<'a>(
    start: ArrayView1<'a, f64>,
    initial: Option<f64>,
    rows: impl IntoIterator<Item = (usize, ArrayView1<'a, f64>, f64)>,
) -> PointTrajectory {
    let rows: Vec<_> = rows.into_iter().collect();
    let mut points = Array2::zeros((rows.len() + 1, start.len()));
    points.row_mut(0).assign(&start);
    let mut iterations = vec![0.0];
    let mut objective_values = vec![initial];
    for (i, (k, point, value)) in rows.into_iter().enumerate() {
        points.row_mut(i + 1).assign(&point);
        iterations.push(k as f64);
        objective_values.push(Some(value));
    }
    PointTrajectory {
        iterations,
        objective_values,
        gradients: vec![None; points.nrows()],
        feasible: vec![None; points.nrows()],
        points,
    }
}

type ResidualFunction<'a> = dyn Fn(ArrayView1<'_, f64>) -> Result<ConstraintResiduals> + 'a;

/// Show the recorded path and constraint violations against the original residuals.
///
/// Supply the starting design and tolerances used for the solve. The residual function
/// must return the same number of constraints at every grid point.
/// Evaluation and drawing errors propagate to the lesson.
#[allow(clippy::too_many_arguments)]
pub fn show_constrained(
    out: &RunOutput,
    name: &str,
    result: &ConstrainedOptimizationResult,
    start: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
    residuals: impl Fn(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>,
    tolerances: &ConstraintTolerances,
) -> Result<()> {
    show_named_constrained(
        out, "", name, result, start, bounds, cost, residuals, tolerances,
    )
}

/// Prefix the files from [`show_constrained`] when a lesson compares several solves.
#[allow(clippy::too_many_arguments)]
pub fn show_named_constrained(
    out: &RunOutput,
    prefix: &str,
    name: &str,
    result: &ConstrainedOptimizationResult,
    start: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
    residuals: impl Fn(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>,
    tolerances: &ConstraintTolerances,
) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let replay = constraint_replay(result, start, &residuals(start)?, tolerances)?;
    // Use the direction before clipping or backtracking, not the accepted displacement.
    let directions = result
        .history
        .iter()
        .map(|row| {
            row.gradient_projection
                .as_ref()
                .and_then(|step| step.direction.as_ref())
                .or_else(|| row.feasible_directions.as_ref().map(|step| &step.direction))
                .or_else(|| row.sqp.as_ref().map(|step| &step.search_direction))
                .map(|direction| direction.view())
        })
        .collect::<Option<Vec<_>>>();
    let gradients = std::iter::once(None)
        .chain(result.history.iter().map(|row| {
            row.linearization.as_ref().map(|model| RetainedGradient {
                origin: model.point.clone(),
                gradient: model.objective_gradient.clone(),
            })
        }))
        .collect();
    let mut path = constraint_path(&replay);
    path.gradients = gradients;
    draw_path(
        out,
        prefix,
        name,
        &path,
        bounds,
        cost,
        directions.as_deref().unwrap_or_default(),
        Some((&replay, &residuals)),
    )
}

/// Draw a constrained model search from recorded objective and feasibility data.
///
/// The residuals must match the replay constraints. Invalid fields and export errors propagate.
pub fn show_constraint_replay(
    out: &RunOutput,
    name: &str,
    replay: &ConstraintReplay,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
    residuals: impl Fn(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>,
) -> Result<()> {
    draw_path(
        out,
        "",
        name,
        &constraint_path(replay),
        bounds,
        cost,
        &[],
        Some((replay, &residuals)),
    )
}

fn constraint_path(replay: &ConstraintReplay) -> PointTrajectory {
    PointTrajectory {
        points: replay.path.clone(),
        iterations: replay.iterations.iter().map(|&k| k as f64).collect(),
        objective_values: replay
            .objective
            .iter()
            .map(|&v| v.is_finite().then_some(v))
            .collect(),
        gradients: vec![None; replay.path.nrows()],
        feasible: replay.records.iter().map(|r| Some(r.feasible)).collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_path(
    out: &RunOutput,
    prefix: &str,
    name: &str,
    path: &PointTrajectory,
    bounds: &PointBounds,
    cost: impl Fn(ArrayView1<'_, f64>) -> f64,
    directions: &[ArrayView1<'_, f64>],
    constraints: Option<(&ConstraintReplay, &ResidualFunction<'_>)>,
) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let lower = bounds.lower().to_vec();
    let upper = bounds.upper().to_vec();
    let values: Vec<_> = path
        .objective_values
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let dimension = path.points.ncols();
    let limits =
        |k: usize| design_limits(lower[k], upper[k], &path.points.column(k).to_vec(), true);
    let grid = if dimension == 2 {
        Some(objective_landscape(
            path.points.row(0),
            0,
            1,
            limits(0)?,
            limits(1)?,
            bounds.lower().view(),
            bounds.upper().view(),
            &LandscapeOptions::default(),
            |rows: ArrayView2<'_, f64>| Ok(rows.rows().into_iter().map(&cost).collect()),
        )?)
    } else {
        None
    };
    let mut contours = Vec::new();
    if let Some(grid) = &grid {
        if let Some(levels) = grid.quantile_levels(10) {
            contours.push(grid.background(&levels, &FieldLimits::default())?);
        }
        say!(
            out,
            "The contour grid uses {} cost evaluations outside the run.",
            grid.values.len()
        );
    }
    let [width, height] = PANEL_SIZE;
    let figure = FigureOptions {
        width,
        height,
        ..Default::default()
    };
    let mut inequalities = Vec::new();
    let mut equalities = Vec::new();
    if let (Some((_, evaluate)), Some(grid)) = (constraints, &grid) {
        let start = evaluate(path.points.row(0))?;
        let shape = grid.values.dim();
        inequalities = vec![Array2::zeros(shape); start.inequality.len()];
        equalities = vec![Array2::zeros(shape); start.equality.len()];
        for ((j, i), _) in grid.values.indexed_iter() {
            let row = evaluate(array![grid.x[i], grid.y[j]].view())?;
            if row.inequality.len() != inequalities.len() || row.equality.len() != equalities.len()
            {
                return Err(DesignOptError::InvalidInput(
                    "The number of constraints changed across the grid.".into(),
                ));
            }
            for (field, &v) in inequalities.iter_mut().zip(&row.inequality) {
                field[[j, i]] = v
            }
            for (field, &v) in equalities.iter_mut().zip(&row.equality) {
                field[[j, i]] = v
            }
        }
    }
    let inequality: Vec<_> = inequalities.iter().map(|m| m.view()).collect();
    let equality: Vec<_> = equalities.iter().map(|m| m.view()).collect();
    if let Some((replay, _)) = constraints {
        let slice = grid.as_ref().map(|g| ConstraintSlice {
            x: &g.x,
            y: &g.y,
            inequality: &inequality,
            equality: &equality,
        });
        let data = replay.data(
            bounds.lower().view(),
            bounds.upper().view(),
            contours.first(),
            slice.as_ref(),
        );
        // The constraint renderer supports a moving design only on a two-variable slice.
        let frames = if dimension == 2 {
            data.frame_count()
        } else {
            1
        };
        out.write_replay(
            &format!("{prefix}constraints"),
            frames,
            frames.saturating_sub(1),
            |k| {
                constraint_progress_svg(
                    &data,
                    (dimension == 2).then_some(k),
                    &ConstraintProgressOptions {
                        optimization_method: Some(name.into()),
                        ..Default::default()
                    },
                    &figure,
                )
            },
        )?;
    }
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &path.iterations,
            designs: path.points.view(),
            objective_values: &values,
            lower_bounds: &lower,
            upper_bounds: &upper,
            feasible: path
                .feasible
                .iter()
                .any(Option::is_some)
                .then_some(&path.feasible),
        },
        landscape: grid.as_ref().map(|grid| LandscapeData {
            x: &grid.x,
            y: &grid.y,
            objective: Some(grid.values.view()),
            inequality,
            equality,
        }),
        gradient: path
            .gradients
            .get(1)
            .and_then(Option::as_ref)
            .filter(|_| dimension == 2)
            .map(|first| GradientArrow {
                origin: [first.origin[0], first.origin[1]],
                gradient: [first.gradient[0], first.gradient[1]],
                label: "First recorded gradient".into(),
            }),
    };
    // Scalar runs have no separate progress panel to identify the displayed history.
    let history_title = if dimension == 1 { name } else { "" };
    let dashboard = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        &FigureOptions {
            // Leave room for scientific tick labels and the contour key.
            width: 440,
            height: 320,
            title: history_title.into(),
            ..Default::default()
        },
    )?;
    out.write_svg(&format!("{prefix}dashboard.svg"), &dashboard.figure)?;
    let history = DesignHistoryData {
        iterations: &path.iterations,
        designs: path.points.view(),
        lower_bounds: &lower,
        upper_bounds: &upper,
    };
    let cell = FigureOptions {
        width: if dimension == 1 { 640 } else { 356 },
        height: 314,
        title: format!("{name} design path"),
        axes_font_size: 15.,
        legend_font_size: 17.,
        label_font_size: 17.,
        ..Default::default()
    };
    out.write_replay(
        &format!("{prefix}matrix"),
        path.points.nrows(),
        path.points.nrows() - 1,
        |k| designopt_plotting::design_matrix_svg(&history, None, Some(k), &cell),
    )?;
    let variables = design_variable_summaries_svg(
        &history,
        &Default::default(),
        &FigureOptions {
            title: history_title.into(),
            ..figure.clone()
        },
    )?;
    for (i, plot) in variables.iter().enumerate() {
        out.write_svg(&format!("{prefix}variable_{}.svg", i + 1), plot)?;
    }
    if dimension >= 2 {
        let iterations: Vec<_> = path.iterations.iter().map(|&k| k as usize).collect();
        let progress = ObjectiveProgressData {
            path: path.points.view(),
            iterations: &iterations,
            objective: &values,
            lower: bounds.lower().view(),
            upper: bounds.upper().view(),
            populations: None,
            contours: &contours,
        };
        out.write_replay(
            &format!("{prefix}progress"),
            progress.frame_count(),
            progress.frame_count().saturating_sub(1),
            |k| {
                objective_progress_svg(
                    &progress,
                    Some(k),
                    &ObjectiveProgressOptions {
                        algorithm: Some(name.into()),
                        // A step along an active face can vary by only roundoff on one axis.
                        use_design_space_as_axis_limits: constraints.is_some(),
                        ..Default::default()
                    },
                    &figure,
                )
            },
        )?;
    }
    if directions.is_empty() {
        return Ok(());
    }
    if directions.len() + 1 != path.points.nrows() {
        return Err(missing());
    }
    let mut steps = Vec::new();
    for (i, &search_direction) in directions.iter().enumerate() {
        let g = path.gradients[i + 1].as_ref().ok_or_else(missing)?;
        steps.push(GradientStep {
            iteration: path.iterations[i + 1] as usize,
            starting_point: g.origin.view(),
            point: path.points.row(i + 1),
            gradient: g.gradient.view(),
            search_direction,
        });
    }
    if (2..=3).contains(&dimension) {
        let directions = GradientProgressData {
            initial_point: path.points.row(0),
            steps: &steps,
            lower: bounds.lower().view(),
            upper: bounds.upper().view(),
            contour: contours.first(),
        };
        out.write_replay(
            &format!("{prefix}directions"),
            directions.frame_count(),
            directions.frame_count().saturating_sub(1),
            |k| {
                gradient_progress_svg(
                    &directions,
                    Some(k),
                    &GradientProgressOptions {
                        optimization_method: name.into(),
                        ..Default::default()
                    },
                    &FigureOptions {
                        height: 600,
                        ..figure.clone()
                    },
                )
            },
        )?;
    }
    let starts: Vec<_> = steps.iter().map(|s| s.iteration as f64).collect();
    let norms: Vec<_> = steps
        .iter()
        .map(|s| s.gradient.dot(&s.gradient).sqrt())
        .collect();
    out.write_svg(
        &format!("{prefix}gradient_norm.svg"),
        &history_xy_svg(
            &starts,
            &norms,
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &FigureOptions {
                title: "Gradient at each step start".into(),
                ..figure.clone()
            },
            &AxesOptions {
                x_label: "Iteration".into(),
                y_label: "Gradient norm".into(),
                ..Default::default()
            },
        )?,
    )?;
    Ok(())
}
