//! Minimize a convex quadratic with steepest descent and a line search, and inspect a budget-limited search.
//! Steepest descent moves along the negative gradient. A line search then selects how far to move.
//! From `designoptrs`: `cargo run -p designopt-examples --bin steepest_descent -- --diagnostics`.
//! A plain run saves its console lines, `point_history.svg`, and the result dashboard `dashboard.svg`
//! in a new run folder below `RESULTS`, then opens the figure index. Add `--no-show` to keep the
//! viewer closed, or `--no-save` to write no file. `--diagnostics` also prints one line per retained
//! iteration record. `--help` lists the options.
//!
//! Problem: minimize the elongated quadratic `(x1 - 1)^2 + 2 (x2 + 2)^2` in `[-5, 5]^2` from `[4, 3]`, with
//! an analytic gradient and at most 40 iterations. The minimum is `[1, -2]` with the objective 0. Projection
//! keeps every trial design inside the box. The curvature along `x2` is twice the curvature along `x1`, so the
//! gradient does not point at the minimum. Each line search ends where the path touches a contour, so
//! consecutive steps are near perpendicular and the path zigzags. The objective falls by a near-constant
//! factor per iteration (linear convergence), which the logarithmic objective history shows as a near-straight
//! descent.
//!
//! Output: the returned point and objective, the status, success, box feasibility, and the projected gradient
//! norm (the stationarity evidence), then the objective calls and gradient attempts. The run returns an error
//! when the search does not reach `[1, -2]` within `1e-5`. A saved run draws the accepted objective history and
//! the result dashboard; the dashboard grid and the gradient probe are extra objective calls outside the solver
//! counts, and the run prints them.
//!
//! Second part: a pattern search with a budget of one objective call. It returns a box-feasible design without
//! success: a work limit leaves the best evaluated design, but it does not establish an optimum.
//!
//! Read tutorial 01 first. Tutorial 06 continues with point optimization: it compares the minimization
//! of a distance with the minimization of a performance score.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, DASHBOARD_PANEL_SIZE, RunOptions, say};
use designopt_plotting::{
    AxesOptions, FigureOptions, GradientArrow, HistoryLine, HistoryOrder, LandscapeData,
    PointHistoryData, PointResultData, PointResultPlotOptions, history_xy_svg,
    point_optimization_results_svg,
};
use designopt_point::differentiation::finite_difference_gradient;
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, PatternSearchOptions, PointBounds, pattern_search,
};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Minimize a convex quadratic with steepest descent \
     and a line search, and inspect a budget-limited search.";

/// Run the steepest-descent search and the one-call pattern search of the file header, and print their evidence.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok((point[0] - 1.0).powi(2) + 2.0 * (point[1] + 2.0).powi(2));
    let mut gradient =
        |point: ArrayView1<'_, f64>| Ok(array![2.0 * (point[0] - 1.0), 4.0 * (point[1] + 2.0)]);
    let options = LocalOptions {
        max_iterations: 40,
        // The default objective tolerance 1e-6 stops the zigzag at an objective near 1e-8, where the
        // gradient is still above its tolerance (status stalled). A smaller objective tolerance lets the
        // gradient test decide convergence.
        objective_tolerance: 1e-10,
        // A saved run draws the objective history, so it retains the history too.
        retain_history: out.diagnostics() || out.folder().is_some(),
        ..Default::default()
    };
    let callbacks = GradientCallbacks {
        gradient: Some(&mut gradient),
        ..Default::default()
    };
    // Projection keeps trial designs inside the box. The line search chooses each accepted step length.
    let result = steepest_descent(
        &mut objective,
        array![4.0, 3.0].view(),
        &bounds,
        &options,
        callbacks,
    )?;
    say!(out, "Analytic minimum: [1, -2]; objective: 0");
    say!(
        out,
        "Point: {}; objective: {:?}",
        result.point,
        result.objective_value
    );
    say!(
        out,
        "Status: {}; success: {}; box feasible: {:?}; projected gradient norm: {:?}",
        result.status.as_str(),
        result.success,
        result.feasible,
        result.projected_gradient_norm
    );
    say!(
        out,
        "Objective calls: {}; gradient attempts: {}; elapsed: {:.6} seconds",
        result.counts.objective,
        result.counts.gradient,
        result.elapsed_seconds
    );
    if !result.success
        || result.objective_value.is_none_or(|value| value > 1e-10)
        || (result.point[0] - 1.0).abs() > 1e-5
        || (result.point[1] + 2.0).abs() > 1e-5
    {
        return Err(DesignOptError::Numerical(
            "quadratic lesson did not reach its known analytic solution; inspect the printed termination evidence".into(),
        ));
    }
    if out.diagnostics() {
        for record in &result.history {
            say!(
                out,
                "Step {}: objective {:.8}, step {:.6}, accepted {}",
                record.iteration,
                record.objective_value,
                record.step_size,
                record.step_accepted
            );
        }
    }
    if out.folder().is_some() {
        // Retained records can have gaps. Use their actual iteration coordinates instead of renumbering them.
        let iterations: Vec<f64> = result
            .history
            .iter()
            .map(|record| record.iteration as f64)
            .collect();
        let values: Vec<f64> = result
            .history
            .iter()
            .map(|record| record.objective_value)
            .collect();
        out.write_svg(
            "point_history.svg",
            &history_xy_svg(
                &iterations,
                &values,
                HistoryOrder::StrictlyIncreasing,
                HistoryLine::Straight,
                &FigureOptions {
                    title: "Accepted objective history".into(),
                    ..FigureOptions::default()
                },
                &AxesOptions {
                    x_label: "Iteration".into(),
                    y_label: "objective".into(),
                    ..AxesOptions::default()
                },
            )?,
        )?;
        // The dashboard reads the initial design and every retained record as plain arrays.
        // An unavailable scalar is None in the trajectory and NaN (missing) in the figure.
        let trajectory = result.trajectory();
        let objective_values: Vec<f64> = trajectory
            .objective_values
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        // The contour and surface panels need the objective on a grid: 101 by 101 nodes over the
        // bounds, indexed [y, x]. The step 0.1 puts nodes on the minimum [1, -2], so the color key
        // starts at the true minimum 0. These calls lie outside the solver counts printed above.
        let nodes = Array1::linspace(-5.0, 5.0, 101);
        let mut grid_evaluations = 0;
        let mut landscape = Array2::zeros((nodes.len(), nodes.len()));
        for ((j, i), value) in landscape.indexed_iter_mut() {
            *value = objective(array![nodes[i], nodes[j]].view())?;
            grid_evaluations += 1;
        }
        // The schematic arrow shows the finite-difference gradient at the start design. The
        // function returns no count, so a counting closure counts its probe calls.
        let start = trajectory.points.row(0).to_owned();
        let mut probes = 0;
        let mut counted = |point: ArrayView1<'_, f64>| {
            probes += 1;
            objective(point)
        };
        let gradient = finite_difference_gradient(
            &mut counted,
            start.view(),
            Some(&bounds),
            &CoordinateControl::Scalar(DEFAULT_GRADIENT_STEP),
            &CoordinateControl::Scalar(1.0),
            None,
        )?;
        let data = PointResultData {
            history: PointHistoryData {
                iterations: &trajectory.iterations,
                designs: trajectory.points.view(),
                objective_values: &objective_values,
                lower_bounds: &[-5.0, -5.0],
                upper_bounds: &[5.0, 5.0],
                feasible: None,
            },
            landscape: Some(LandscapeData {
                x: nodes.as_slice().expect("linspace is contiguous"),
                y: nodes.as_slice().expect("linspace is contiguous"),
                objective: Some(landscape.view()),
                inequality: Vec::new(),
                equality: Vec::new(),
            }),
            gradient: Some(GradientArrow {
                origin: [start[0], start[1]],
                gradient: [gradient[0], gradient[1]],
                label: "gradient at the start".into(),
            }),
        };
        let dashboard = point_optimization_results_svg(
            &data,
            &PointResultPlotOptions::default(),
            // The result dashboard keeps its panel size: the panel count sets the frame.
            &FigureOptions {
                width: DASHBOARD_PANEL_SIZE[0],
                height: DASHBOARD_PANEL_SIZE[1],
                ..FigureOptions::default()
            },
        )?;
        out.write_svg("dashboard.svg", &dashboard.figure)?;
        say!(
            out,
            "Dashboard background: {grid_evaluations} grid evaluations and {probes} gradient-probe evaluations outside the solver counts."
        );
    }
    let partial = pattern_search(
        &mut objective,
        array![0.25, 0.25].view(),
        &bounds.finite_box()?,
        &PatternSearchOptions {
            max_evaluations: Some(1),
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        None,
    )?;
    say!(
        out,
        "One-call pattern search: status {}, objective {:?}, box feasible {:?}, success {}",
        partial.status.as_str(),
        partial.objective_value,
        partial.feasible,
        partial.success
    );
    say!(
        out,
        "A work limit leaves the best evaluated design. It does not establish an optimum."
    );
    out.finish()
}
