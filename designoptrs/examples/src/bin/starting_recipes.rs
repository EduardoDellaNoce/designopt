//! Solve a bounded constrained point problem with explicit physical checks and work budgets.
//! From `designoptrs`: `cargo run -p designopt-examples --bin starting_recipes -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--diagnostics` also retains the iteration histories. `--help` lists the options.
//!
//! Problem: minimize the squared distance `(x - 1)^2 + (y - 1)^2` over `[0, 2]^2` subject to `x + y - 1 <= 0`,
//! from `[0.25, 0.25]`. The problem is convex and dimensionless. Its exact solution is `[0.5, 0.5]` with the
//! objective 0.5.
//!
//! Method: sequential quadratic programming (SQP). Each iteration solves a quadratic model of the objective with
//! the linearized constraint. A merit-function line search evaluates the actual responses before it accepts a
//! step. The work budgets are 40 iterations and 300 evaluations.
//!
//! Output: the analytic optimum, the returned point and objective, the status, and the separate result flags
//! (feasible, final checked, converged, success). Then the stationarity and complementarity measures and the
//! objective and constraint call counts. A stop at a work limit does not establish an optimum, so read the flags,
//! not only the point. The run returns an error when the search does not reach `[0.5, 0.5]` within `1e-5` with a
//! checked feasible point. Continue with `tutorial_02_box_solution_space` for a region of acceptable designs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};
use ndarray::{Array1, ArrayView1, array};

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Solve a bounded constrained point problem with explicit physical checks and work budgets.";

/// Solve the problem of the file header with SQP, print the result flags, and check the analytic solution.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![0.0, 0.0], array![2.0, 2.0])?;
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok((point[0] - 1.0).powi(2) + (point[1] - 1.0).powi(2));
    let mut residual = |point: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![point[0] + point[1] - 1.0], Array1::zeros(0))
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 1e-7)?)?;
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations: 40,
            max_evaluations: Some(300),
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        quadratic_program_options: designopt_point::programming::ActiveSetOptions {
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = sequential_quadratic_programming(
        &mut objective,
        array![0.25, 0.25].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    say!(out, "Analytic optimum: [0.5, 0.5]; objective 0.5");
    say!(
        out,
        "Point: {}; objective: {:?}",
        result.point,
        result.objective_value
    );
    say!(
        out,
        "Status: {}; feasible: {:?}; final checked: {}; converged: {}; success: {}",
        result.status.as_str(),
        result.feasible,
        result.final_checked,
        result.converged,
        result.success
    );
    say!(
        out,
        "Stationarity: {:?}; complementarity: {:?}; objective calls: {}; constraint calls: {}",
        result.stationarity,
        result.complementarity,
        result.counts.objective,
        result.counts.constraints
    );
    say!(out, "{}", result.message);
    if !result.success
        || !result.final_checked
        || result.feasible != Some(true)
        || result
            .objective_value
            .is_none_or(|value| (value - 0.5).abs() > 1e-5)
        || result.point.iter().any(|value| (*value - 0.5).abs() > 1e-5)
    {
        return Err(DesignOptError::Numerical(
            "constrained recipe did not reach its known analytic solution; inspect the printed physical checks and termination".into(),
        ));
    }
    say!(
        out,
        "For a region of acceptable designs, continue with tutorial_02_box_solution_space."
    );
    out.finish()
}
