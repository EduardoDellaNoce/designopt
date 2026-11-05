//! Solve a bounded constrained point problem with explicit physical checks and work budgets.
//! From `designoptrs`: `cargo run -p designopt-examples --bin starting_recipes -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::LessonOptions;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};
use ndarray::{Array1, ArrayView1, array};

/// Minimize squared distance to `[1, 1]` over `[0, 2]^2`, subject to `x+y-1 <= 0`.
/// The dimensionless convex problem has exact solution `[0.5, 0.5]` and objective 0.5.
/// Print actual termination and independently checked feasibility. A work limit does not establish an optimum.
fn main() -> Result<()> {
    let command = LessonOptions::from_env_for(true, false)?;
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
            retain_history: command.diagnostics,
            ..Default::default()
        },
        quadratic_program_options: designopt_point::programming::ActiveSetOptions {
            retain_history: command.diagnostics,
            ..Default::default()
        },
        ..Default::default()
    };
    // Each quadratic model approximates the local objective and linearized constraint.
    // A merit-function line search checks actual model responses before accepting a step.
    let result = sequential_quadratic_programming(
        &mut objective,
        array![0.25, 0.25].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    println!("Analytic optimum: [0.5, 0.5]; objective 0.5");
    println!(
        "Point: {}; objective: {:?}",
        result.point, result.objective_value
    );
    println!(
        "Status: {}; feasible: {:?}; final checked: {}; converged: {}; success: {}",
        result.status.as_str(),
        result.feasible,
        result.final_checked,
        result.converged,
        result.success
    );
    println!(
        "Stationarity: {:?}; complementarity: {:?}; objective calls: {}; constraint calls: {}",
        result.stationarity,
        result.complementarity,
        result.counts.objective,
        result.counts.constraints
    );
    println!("{}", result.message);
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
    println!("For a region of acceptable designs, continue with tutorial_02_box_solution_space.");
    Ok(())
}
