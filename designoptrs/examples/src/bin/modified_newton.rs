//! Why does Newton need a curvature correction in a bending valley?
//!
//! On the bowl the Hessian is diagonal. Dividing each downhill component by its curvature
//! gives the displacement to (1, 2). In the Rosenbrock valley a negative eigenvalue means
//! the local quadratic bends downhill in one direction. A diagonal shift raises both
//! eigenvalues so the model has a minimum. The full run aims for (1, 1).
//!
//! Try starting the valley run at (0.1, 0.01). Does the first Hessian still need a shift?
//! Run `cargo run -p designopt-examples --bin modified_newton` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, ModifiedNewtonOptions, modified_newton},
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn valley(x: ArrayView1<'_, f64>) -> f64 {
    (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why does Newton need a curvature correction in a bending valley?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    // Let the gradient test decide convergence when cost changes become small.
    let local = LocalOptions {
        objective_tolerance: 1e-12,
        ..Default::default()
    };

    let options = ModifiedNewtonOptions {
        local,
        ..Default::default()
    };
    let example = modified_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
        None,
    )?;
    explain_steps(&out, &start, &example)?;

    let bounds = PointBounds::new(array![0.0, 0.0], array![1.5, 1.5])?;
    let result = modified_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(valley(x)),
        array![0.1, 0.5].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
        None,
    )?;
    let first = &result.history[0];
    let h = first.hessian.as_ref().expect("retained Hessian");
    let [smallest, _] = designopt_examples::point_lessons::symmetric_eigenvalues([
        [h[[0, 0]], h[[0, 1]]],
        [h[[1, 0]], h[[1, 1]]],
    ]);
    let shift = first.hessian_shift.expect("recorded shift");
    say!(out, "Valley Hessian {h}");
    say!(
        out,
        "Smallest eigenvalue {smallest:.4}   shift {shift:.4}   corrected {:.4}",
        smallest + shift
    );

    let target = array![1.0, 1.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {}   cost {:.5e}   distance to {} = {distance:.3e}",
        result.point,
        valley(result.point.view()),
        target
    );
    show_run(&out, "Modified Newton", &result, &bounds, valley)?;
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    start: &ndarray::Array1<f64>,
    example: &designopt_point::gradient_methods::GradientOptimizationResult,
) -> Result<()> {
    let downhill = array![2.0 * (1.0 - start[0]), 8.0 * (2.0 - start[1])];
    let direction = downhill / array![2.0, 8.0];
    say!(
        out,
        "Bowl prediction {direction}   recorded {}   first design {}",
        example.history[0]
            .search_direction
            .as_ref()
            .expect("retained direction"),
        example.history[0].point
    );
    Ok(())
}
