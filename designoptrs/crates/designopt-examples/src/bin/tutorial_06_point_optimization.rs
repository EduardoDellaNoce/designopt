//! Minimize a convex quadratic with steepest descent and a line search, and inspect a budget-limited search.
//! Steepest descent moves along the negative gradient. A line search then selects how far to move.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_06_point_optimization -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::LessonOptions;
use designopt_plotting::{HistoryOrder, PlotOptions, history_xy_svg};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::{PatternSearchOptions, PointBounds, pattern_search};
use ndarray::{ArrayView1, array};

/// Minimize squared distance to `[1, -2]` in finite dimensionless bounds.
/// Print convergence, feasibility, stationarity evidence, and actual work separately.
/// The search starts at `[4, 3]` in `[-5, 5]^2` and allows 40 iterations, as the Python lesson does.
/// A one-call pattern-search result demonstrates that a feasible incumbent can lack optimality evidence.
fn main() -> Result<()> {
    let command = LessonOptions::from_env()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok((point[0] - 1.0).powi(2) + (point[1] + 2.0).powi(2));
    let mut gradient =
        |point: ArrayView1<'_, f64>| Ok(array![2.0 * (point[0] - 1.0), 2.0 * (point[1] + 2.0)]);
    let options = LocalOptions {
        max_iterations: 40,
        retain_history: command.diagnostics || command.output_directory.is_some(),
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
    println!("Analytic minimum: [1, -2]; objective: 0");
    println!(
        "Point: {}; objective: {:?}",
        result.point, result.objective_value
    );
    println!(
        "Status: {}; success: {}; box feasible: {:?}; projected gradient norm: {:?}",
        result.status.as_str(),
        result.success,
        result.feasible,
        result.projected_gradient_norm
    );
    println!(
        "Objective calls: {}; gradient attempts: {}; elapsed: {:.6} seconds",
        result.counts.objective, result.counts.gradient, result.elapsed_seconds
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
    if command.diagnostics {
        for record in &result.history {
            println!(
                "Step {}: objective {:.8}, step {:.6}, accepted {}",
                record.iteration, record.objective_value, record.step_size, record.step_accepted
            );
        }
    }
    if command.output_directory.is_some() {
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
        command.write_svg(
            "point_history.svg",
            &history_xy_svg(
                &iterations,
                &values,
                HistoryOrder::StrictlyIncreasing,
                &PlotOptions {
                    title: "Accepted objective history".into(),
                    x_label: "Iteration".into(),
                    y_label: "squared distance".into(),
                    ..Default::default()
                },
            )?,
        )?;
    }
    let partial = pattern_search(
        &mut objective,
        array![0.25, 0.25].view(),
        &bounds.finite_box()?,
        &PatternSearchOptions {
            max_evaluations: Some(1),
            retain_history: command.diagnostics,
            ..Default::default()
        },
        None,
    )?;
    println!(
        "One-call pattern search: status {}, objective {:?}, box feasible {:?}, success {}",
        partial.status.as_str(),
        partial.objective_value,
        partial.feasible,
        partial.success
    );
    println!("A work limit leaves the best evaluated design. It does not establish an optimum.");
    Ok(())
}
