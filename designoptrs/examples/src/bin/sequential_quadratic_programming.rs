//! Why does the first quadratic step stop short?
//!
//! Minimize half the squared distance to (2, 0) on the unit disk.
//! The nearest point is (1, 0), with cost 0.5. The residual
//! c = x² + y² - 1 is positive outside the disk.
//!
//! The initial quadratic model matches the objective. Linearizing the
//! circle at (0.5, 0.5) gives x + y <= 1.5. The closest point to (2, 0)
//! in this half-plane is (1.75, -0.25). It lies outside the disk.
//! The line search weighs the cost against the violation. It takes only
//! part of the proposed step. The next model uses the new tangent.
//!
//! Compare merit at a full step and at the selected step in `line_search.svg`.
//! The plotted scalar objective includes the weighted constraint violation.
//!
//! Run `cargo run -p designopt-examples --bin sequential_quadratic_programming` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::gradient_views::show_search;
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SqpOptions,
    sequential_quadratic_programming,
};
use ndarray::{ArrayView1, array};

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    ((p[0] - 2.).powi(2) + p[1].powi(2)) / 2.
}

fn circle(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p.dot(&p) - 1.], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Check the first quadratic model against the circle.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let start = array![0.5, 0.5];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = SqpOptions::default();
    let result = sequential_quadratic_programming(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        start.view(),
        &bounds,
        &mut limits,
        &options,
        None,
    )?;
    explain_steps(&out, &result)?;

    let point = result.point.view();
    let residual = point.dot(&point) - 1.;
    let error = cost(point) - 0.5;
    let distance = (point[0] - 1.).hypot(point[1]);
    say!(
        out,
        "{} after {} iterations and {} objective evaluations. Final design {:.9}.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        point
    );
    say!(
        out,
        "Circle residual {residual:.3e}. Cost minus 0.5 {error:.3e}. Distance to (1, 0) {distance:.3e}."
    );
    if !(result.success && residual <= 1e-6 && distance < 2e-6 && error.abs() < 2e-6) {
        return Err(DesignOptError::Numerical(format!(
            "Expected the closest point (1, 0) on the disk. {}",
            result.message
        )));
    }
    show_constrained(
        &out,
        "Sequential quadratic programming",
        &result,
        start.view(),
        &bounds,
        cost,
        circle,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    let step = first
        .sqp
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing first quadratic model.".into()))?;
    let normal = array![1., 1.];
    let target = array![2., 0.];
    let predicted = &target - (normal.dot(&target) - 1.5) / normal.dot(&normal) * &normal;
    let proposal = &step.starting_point + &step.search_direction;
    say!(
        out,
        "Projected target {predicted}. Recorded model minimum {proposal:.6}."
    );
    say!(
        out,
        "Full step residual {:.5}. Accepted fraction {:.6}. Actual residual {:.5}.",
        proposal.dot(&proposal) - 1.,
        step.step_size,
        first.point.dot(&first.point) - 1.
    );
    if !((&proposal - &predicted).iter().all(|v| v.abs() < 1e-6)
        && step.step_size > 0.
        && step.step_size < 1.)
    {
        return Err(DesignOptError::Numerical(
            "Expected a shortened step toward the projected target.".into(),
        ));
    }
    let search = step
        .line_search
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing merit search.".into()))?;
    let merit = |t: f64| {
        let p = &step.starting_point + t * &step.search_direction;
        cost(p.view()) + step.inequality_weights[0] * (p.dot(&p) - 1.).max(0.)
    };
    say!(
        out,
        "Merit at a full step {:.6}. Accepted merit {:.6}.",
        merit(1.),
        merit(step.step_size)
    );
    show_search(
        out,
        "Search objective = merit (cost + weighted violation)",
        first.iteration,
        search,
        step.step_size,
        merit(step.step_size),
        merit,
    )?;
    Ok(())
}
