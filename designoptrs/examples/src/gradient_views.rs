//! Write existing result and step views for two-variable gradient lessons.
//! The figures sample the objective outside the solver's evaluation counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::progress_views::{gradient_steps, line_search_replay};
use crate::{DASHBOARD_PANEL_SIZE, PANEL_SIZE, RunOutput, say};
use designopt_core::{DesignOptError, Result};
use designopt_plotting::{
    AxesOptions, DesignHistoryData, FieldLimits, FigureOptions, GradientArrow,
    GradientProgressData, GradientProgressOptions, HistoryLine, HistoryOrder, LandscapeData,
    LandscapeOptions, ObjectiveProgressData, ObjectiveProgressOptions, PointHistoryData,
    PointResultData, PointResultPlotOptions, WolfeTrace, WolfeTrial, design_variable_summaries_svg,
    gradient_progress_svg, history_xy_svg, line_search_progress_svg, objective_landscape,
    objective_progress_svg, point_optimization_results_svg, wolfe_conditions_svg,
};
use designopt_point::{
    PointBounds, gradient_methods::GradientOptimizationResult, trajectory::RetainedTrajectory,
};
use ndarray::{ArrayView1, ArrayView2};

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
    let path = result.trajectory();
    let steps = gradient_steps(result)?;
    let first = steps.first().ok_or_else(missing)?;
    let lower = bounds.lower().to_vec();
    let upper = bounds.upper().to_vec();
    let values: Vec<_> = path
        .objective_values
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let grid = objective_landscape(
        path.points.row(0),
        0,
        1,
        (lower[0], upper[0]),
        (lower[1], upper[1]),
        bounds.lower().view(),
        bounds.upper().view(),
        &LandscapeOptions::default(),
        |rows: ArrayView2<'_, f64>| Ok(rows.rows().into_iter().map(cost).collect()),
    )?;
    let levels = grid.quantile_levels(10).ok_or_else(missing)?;
    let contour = grid.background(&levels, &FieldLimits::default())?;
    let [width, height] = PANEL_SIZE;
    let figure = FigureOptions {
        width,
        height,
        ..Default::default()
    };
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &path.iterations,
            designs: path.points.view(),
            objective_values: &values,
            lower_bounds: &lower,
            upper_bounds: &upper,
            feasible: None,
        },
        landscape: Some(LandscapeData {
            x: &grid.x,
            y: &grid.y,
            objective: Some(grid.values.view()),
            inequality: vec![],
            equality: vec![],
        }),
        gradient: Some(GradientArrow {
            origin: [first.starting_point[0], first.starting_point[1]],
            gradient: [first.gradient[0], first.gradient[1]],
            label: "Gradient at the start".into(),
        }),
    };
    let dashboard = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        &FigureOptions {
            width: DASHBOARD_PANEL_SIZE[0],
            height: DASHBOARD_PANEL_SIZE[1],
            ..Default::default()
        },
    )?;
    out.write_svg("dashboard.svg", &dashboard.figure)?;
    let variables = design_variable_summaries_svg(
        &DesignHistoryData {
            iterations: &path.iterations,
            designs: path.points.view(),
            lower_bounds: &lower,
            upper_bounds: &upper,
        },
        &Default::default(),
        &figure,
    )?;
    for (i, plot) in variables.iter().enumerate() {
        out.write_svg(&format!("variable_{}.svg", i + 1), plot)?;
    }
    let iterations: Vec<_> = path.iterations.iter().map(|&k| k as usize).collect();
    let progress = ObjectiveProgressData {
        path: path.points.view(),
        iterations: &iterations,
        objective: &values,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        populations: None,
        contours: std::slice::from_ref(&contour),
    };
    out.write_svg(
        "progress.svg",
        &objective_progress_svg(
            &progress,
            None,
            &ObjectiveProgressOptions {
                algorithm: Some(name.into()),
                use_design_space_as_axis_limits: false,
                ..Default::default()
            },
            &figure,
        )?,
    )?;
    let directions = GradientProgressData {
        initial_point: result.initial_point.view(),
        steps: &steps,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        contour: Some(&contour),
    };
    out.write_svg(
        "directions.svg",
        &gradient_progress_svg(
            &directions,
            None,
            &GradientProgressOptions {
                optimization_method: name.into(),
                ..Default::default()
            },
            &FigureOptions {
                height: 600,
                ..figure.clone()
            },
        )?,
    )?;
    let starts: Vec<_> = steps.iter().map(|s| s.iteration as f64).collect();
    let norms: Vec<_> = steps
        .iter()
        .map(|s| s.gradient.dot(&s.gradient).sqrt())
        .collect();
    out.write_svg(
        "gradient_norm.svg",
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
    let step = &result.history[0];
    let replay = line_search_replay(step)?;
    let trace = replay.trace();
    let curve: Vec<_> = trace
        .curve_step_sizes(100)?
        .iter()
        .map(|&t| cost((&step.starting_point + &(&first.search_direction * t)).view()))
        .collect();
    out.write_svg(
        "line_search.svg",
        &line_search_progress_svg(
            &trace,
            Some(&curve),
            None,
            &FigureOptions {
                height: 396,
                ..figure.clone()
            },
        )?,
    )?;
    let search = step.line_search.as_ref().ok_or_else(missing)?;
    if search.wolfe_options.is_some() {
        show_wolfe(out, "wolfe.svg", search)?;
    }
    say!(
        out,
        "The contour grid and line profile use {} extra cost evaluations outside the run.",
        grid.values.len() + curve.len()
    );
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

/// Draw the step multipliers in evaluation order for the first retained search.
pub fn show_trials(out: &RunOutput, result: &GradientOptimizationResult) -> Result<()> {
    if out.folder().is_none() {
        return Ok(());
    }
    let first = result.history.first().ok_or_else(missing)?;
    let search = first.line_search.as_ref().ok_or_else(missing)?;
    let trial_numbers: Vec<_> = (1..=search.history.len()).map(|i| i as f64).collect();
    let steps: Vec<_> = search.history.iter().map(|t| t.step_size).collect();
    out.write_svg(
        "trial_order.svg",
        &history_xy_svg(
            &trial_numbers,
            &steps,
            HistoryOrder::StrictlyIncreasing,
            HistoryLine::Straight,
            &FigureOptions {
                title: "First line search".into(),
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
