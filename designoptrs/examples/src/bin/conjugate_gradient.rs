//! How does remembering one direction avoid a zigzag?
//!
//! Both methods first reach (-1.4, 2.6) on the same bowl. Fletcher-Reeves adds a fraction
//! of the first direction to the new downhill direction. The two directions are conjugate
//! when their Hessian-weighted inner product is zero. On this quadratic the second exact
//! line search preserves the first minimization. Nonlinear costs can require more steps.
//!
//! Try starting at (-3, 0). Does the second direction still point at (1, 2)?
//! Run `cargo run -p designopt-examples --bin conjugate_gradient` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{
        ConjugateGradientOptions, GradientCallbacks, LocalOptions, conjugate_gradient,
    },
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How does remembering one direction avoid a zigzag?")?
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

    let options = ConjugateGradientOptions {
        local,
        ..Default::default()
    };
    let result = conjugate_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
        None,
    )?;
    explain_steps(&out, &result)?;

    let target = array![1.0, 2.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {}   cost {:.5e}   distance to {} = {distance:.3e}",
        result.point,
        bowl(result.point.view()),
        target
    );
    show_run(&out, "Conjugate gradient", &result, &bounds, bowl)?;
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::gradient_methods::GradientOptimizationResult,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Choose a start that needs at least two directions.".into(),
        ));
    };
    let g0 = first.gradient.as_ref().expect("retained gradient");
    let g1 = second.gradient.as_ref().expect("retained gradient");
    let d0 = first.search_direction.as_ref().expect("retained direction");
    let beta = g1.dot(g1) / g0.dot(g0);
    let d1 = -g1 + d0 * beta;
    say!(
        out,
        "First design {}   Fletcher-Reeves ratio {beta:.6}   recorded weight {:?}",
        first.point,
        second.effective_coefficient
    );
    say!(
        out,
        "Steepest {}   conjugate {d1}   recorded {}",
        -g1,
        second
            .search_direction
            .as_ref()
            .expect("retained direction")
    );
    say!(
        out,
        "Hessian-weighted inner product {:.4e}",
        2.0 * d0[0] * d1[0] + 8.0 * d0[1] * d1[1]
    );
    Ok(())
}
