//! What can two gradients tell us about curvature?
//!
//! The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update starts with the identity here.
//! The new inverse Hessian maps the gradient change back to the displacement. This
//! secant equation fixes its action along one direction. Compare the estimate with
//! the exact diagonal inverse on the bowl. Then follow the updates to (1, 1) in the
//! Rosenbrock valley. The strong Wolfe test limits the slope after each step.
//!
//! Try changing the start on the bowl. Which entries of the estimate change?
//! Run `cargo run -p designopt-examples --bin quasi_newton` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, QuasiNewtonOptions, quasi_newton},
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
        .read_env("What can two gradients tell us about curvature?")?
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

    let options = QuasiNewtonOptions {
        local,
        ..Default::default()
    };
    let example = quasi_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;
    explain_steps(&out, &start, &example)?;

    let bounds = PointBounds::new(array![0.0, 0.0], array![1.5, 1.5])?;
    let mut options = options;
    options.local.line_search =
        designopt_point::line_search::LineSearchOptions::StrongWolfe(Default::default());
    let result = quasi_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(valley(x)),
        array![0.1, 0.5].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;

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
    show_run(&out, "Quasi Newton", &result, &bounds, valley)?;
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
    let [first, second, ..] = example.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The secant check needs two gradients.".into(),
        ));
    };
    let change = second.gradient.as_ref().expect("retained gradient")
        - first.gradient.as_ref().expect("retained gradient");
    let inverse = second
        .inverse_hessian
        .as_ref()
        .expect("retained inverse Hessian");
    say!(
        out,
        "Learned inverse Hessian {inverse}   exact diagonal [0.5, 0.125]"
    );
    say!(
        out,
        "Predicted displacement {}   actual {}",
        inverse.dot(&change),
        &first.point - start
    );
    say!(
        out,
        "Second direction {}",
        second
            .search_direction
            .as_ref()
            .expect("retained direction")
    );
    Ok(())
}
