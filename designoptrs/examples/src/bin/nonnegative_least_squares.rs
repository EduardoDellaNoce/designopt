//! Which coefficient can improve a fit from zero?
//!
//! Fit x + y to 5 and x to 4, with both coefficients nonnegative.
//! At zero each coefficient sits at its lower bound. The largest positive
//! component of the negative gradient gives the largest decrease per unit
//! coordinate move. Release that coefficient and refit it.
//!
//! Try changing the target sum to 3. An exact fit would require y = -1.
//! Check the sign of the negative gradient at the returned y = 0.
//!
//! Run `cargo run -p designopt-examples --bin nonnegative_least_squares` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_point::linear_least_squares::{LinearLeastSquaresOptions, nonnegative_least_squares};
use ndarray::array;

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Which coefficient can improve a fit from zero?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let a = array![[1., 1.], [1., 0.]];
    let b = array![5., 4.];
    let descent = a.t().dot(&b);
    let column = a.column(0);
    let first_x = column.dot(&b) / column.dot(&column);
    say!(
        out,
        "Negative gradient at zero {descent}. Release x first. Its optimum with y fixed at zero is {first_x}."
    );
    let fit = nonnegative_least_squares(
        a.view(),
        b.view(),
        &LinearLeastSquaresOptions::default(),
        None,
    )?;
    explain_steps(&out, &fit)?;

    let target = if b[0] >= b[1] {
        array![b[1], b[0] - b[1]]
    } else {
        array![first_x, 0.]
    };
    let error = &fit.point - &target;
    let distance = error.dot(&error).sqrt();
    let w = a.t().dot(&(&b - a.dot(&fit.point)));
    say!(
        out,
        "Final fit {:.4}. Distance to {target} = {distance:.3e}. Negative gradient {w:.3}.",
        fit.point
    );
    if !fit.success || !distance.is_finite() || distance > 1e-10 {
        return Err(DesignOptError::Numerical(
            "The fit missed the nonnegative minimum.".into(),
        ));
    }
    if out.diagnostics() {
        for row in &fit.history {
            say!(
                out,
                "Free-set solve {}    point {}    cost {:.4}",
                row.iteration,
                row.point,
                row.objective_value
            );
        }
    }
    let residual = a.dot(&fit.point) - &b;
    say!(
        out,
        "{} after {} free-set solves. Residuals {residual:.3}",
        fit.status.as_str(),
        fit.counts.subproblems
    );
    let path = recorded_path(
        fit.initial_point.view(),
        Some(fit.initial_objective_value),
        fit.history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(
        &out,
        "Nonnegative least squares",
        &path,
        fit.model.bounds(),
        |x| {
            let residual = a.dot(&x) - &b;
            0.5 * residual.dot(&residual)
        },
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    fit: &designopt_point::linear_least_squares::LinearLeastSquaresResult,
) -> Result<()> {
    let first = fit
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("No free-set solve.".into()))?;
    say!(
        out,
        "Recorded first point {}. Released index {}.",
        first.point,
        first
            .entering_variable
            .expect("first variable released from zero")
    );
    Ok(())
}
