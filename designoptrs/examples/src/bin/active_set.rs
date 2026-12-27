//! What changes after a quadratic step reaches a bound?
//!
//! Minimize half the squared distance to (4, 3) on `-1 <= x <= 2` and
//! `-1 <= y <= 1`. The active set contains the bounds that hold with equality.
//! From the origin the unconstrained step is (4, 3). The y bound stops
//! the step after one third. The x bound would allow half.
//!
//! Fixing y at 1 leaves a horizontal search toward x = 4. The next step
//! reaches x = 2. At the corner positive upper-bound multipliers (2, 2)
//! balance the gradient. Convexity makes this a global minimum with cost 4.
//!
//! Try starting at (0, 1). Which step disappears from `progress.svg`?
//!
//! Run `cargo run -p designopt-examples --bin active_set` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::programming::{
    ActiveSetOptions, ProgramBounds, QuadraticProgram, solve_quadratic_program,
};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow two active bounds to the nearest point in a box.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let target = array![4., 3.];
    let start = array![0., 0.];
    let upper = array![2., 1.];
    let limits = ProgramBounds::new(array![-1., -1.], upper.clone())?;
    let mut program = QuadraticProgram::new(array![[0.5, 0.], [0., 0.5]], -&target, limits)?;
    program.constant = target.dot(&target) / 2.;
    let result = solve_quadratic_program(&program, start.view(), &ActiveSetOptions::default())?;

    // A coordinate already on its upper bound stays fixed for this target.
    explain_steps(&out, &target, &start, &upper, &result)?;

    let cost = |p: ArrayView1<'_, f64>| ((p[0] - 4.).powi(2) + (p[1] - 3.).powi(2)) / 2.;
    let path = recorded_path(
        result.initial_point.view(),
        Some(cost(result.initial_point.view())),
        result
            .history
            .iter()
            .map(|step| (step.iteration, step.point.view(), cost(step.point.view()))),
    );
    let bounds = PointBounds::new(program.bounds.lower.clone(), program.bounds.upper.clone())?;
    show_path(&out, "Active set", &path, &bounds, cost, &[])?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    target: &ndarray::Array1<f64>,
    start: &ndarray::Array1<f64>,
    upper: &ndarray::Array1<f64>,
    result: &designopt_point::programming::ProgramResult,
) -> Result<()> {
    let mut direction = target - start;
    let mut fraction: f64 = 1.;
    for i in 0..2 {
        if start[i] == upper[i] {
            direction[i] = 0.;
        } else {
            fraction = fraction.min((upper[i] - start[i]) / direction[i]);
        }
    }
    let predicted = start + fraction * &direction;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;
    say!(
        out,
        "First blocking fraction {fraction:.5} predicts {predicted}. Recorded {}.",
        first.point
    );
    for step in &result.history {
        say!(
            out,
            "Design {}. Working inequality indices {:?} (0 for x, 1 for y).",
            step.point,
            step.active_inequalities
        );
    }
    let balance = &result.point - target + &result.upper_bound_multipliers;
    let error = &result.point - upper;
    say!(
        out,
        "Upper bound residuals {error}. Stationarity residual {balance:.3e}."
    );
    if !(result.success
        && result.feasible == Some(true)
        && (&first.point - &predicted).iter().all(|v| v.abs() < 1e-9)
        && error.iter().chain(&balance).all(|v| v.abs() < 1e-9)
        && result
            .objective_value
            .is_some_and(|v| (v - 4.).abs() < 1e-9))
    {
        return Err(DesignOptError::Numerical(format!(
            "Expected the nearest corner (2, 1) with cost 4. {}",
            result.message
        )));
    }
    say!(
        out,
        "{} after {} iterations. Final design {}.",
        result.status.as_str(),
        result.n_iterations,
        result.point
    );
    Ok(())
}
