//! How can two interior values tell us which end to discard?
//!
//! From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
//! limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
//! 20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.
//!
//! First expand the step until a lower sample lies between two higher ones.
//! Here the costs at t = 0.125, 0.25 and 0.5 are 9, 8 and 36. They bracket a
//! minimum. The line has only one valley. If the left interior sample costs
//! less, the minimum cannot lie beyond the right sample. The reverse holds
//! when the right sample costs less. Golden spacing puts the cheaper sample
//! at an interior position for the next comparison. Only one new value is
//! needed. The final parabola through three samples fits this line exactly.
//!
//! Try `sectioning_relative_tolerance: 0.01`. How many more trials does it take?
//! Does the final fit improve on this quadratic?
//!
//! From DesignOptRs, run `cargo run -p designopt-examples --bin golden_section`.
//! Add `-- --no-show` to save the views without opening them.
//! Add `-- --no-save` to check the calculations without writing files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent},
    line_search::{
        GoldenSectionOptions, LineSearchOptions, LineSearchPhase, golden_section_search,
    },
};
use ndarray::{Array1, ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn gradient(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![2.0 * (x[0] - 1.0), 8.0 * (x[1] - 2.0)]
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How can two interior values tell us which end to discard?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let direction = -gradient(start.view());
    let maximum = bounds.maximum_step(start.view(), direction.view())?;
    let slope = gradient(start.view()).dot(&direction);
    let curvature = 2.0 * direction[0].powi(2) + 8.0 * direction[1].powi(2);
    let mut objective = |x: ArrayView1<'_, f64>| Ok(bowl(x));
    let mut derivative = |x: ArrayView1<'_, f64>| Ok(gradient(x));
    let options = GoldenSectionOptions {
        initial_step: 0.0625,
        ..Default::default()
    };
    let search = golden_section_search(
        &mut objective,
        start.view(),
        direction.view(),
        maximum,
        Some(&bounds),
        &options,
        None,
    )?;
    say!(
        out,
        "First line from {start} along {direction} up to t = {maximum}"
    );
    explain_steps(&out, slope, curvature, &search)?;

    let local = LocalOptions {
        objective_tolerance: 1e-12,
        line_search: LineSearchOptions::GoldenSection(options),
        ..Default::default()
    };
    let result = steepest_descent(
        &mut objective,
        start.view(),
        &bounds,
        &local,
        GradientCallbacks {
            gradient: Some(&mut derivative),
            ..Default::default()
        },
    )?;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Choose a start away from the minimum.".into()))?;
    let difference = first.step_size - search.step_size;
    say!(
        out,
        "First solver step t = {:.8}. First design {}. Difference from the standalone step {difference:.3e}",
        first.step_size,
        first.point
    );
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
    show_run(
        &out,
        "Steepest descent (Golden section)",
        &result,
        &bounds,
        bowl,
    )?;
    if !search.converged
        || !first.step_accepted
        || !difference.is_finite()
        || difference.abs() > 1e-12
    {
        return Err(DesignOptError::Numerical(
            "The two searches did not accept the same first step.".into(),
        ));
    }
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    slope: f64,
    curvature: f64,
    search: &designopt_point::line_search::ScalarLineSearchResult,
) -> Result<()> {
    say!(
        out,
        "Phase                     t          cost    working interval"
    );
    let mut previous = search.history[0].working_interval;
    for (index, trial) in search.history.iter().enumerate() {
        let (left, right) = trial.working_interval;
        let decision = match trial.phase {
            LineSearchPhase::Bracketing if index == 0 => "start",
            LineSearchPhase::Bracketing if index == 1 => "initial trial",
            LineSearchPhase::Bracketing => "expand",
            LineSearchPhase::Sectioning if left > previous.0 => "trim left",
            LineSearchPhase::Sectioning if right < previous.1 => "trim right",
            LineSearchPhase::Sectioning => "sample interior",
            LineSearchPhase::QuadraticInterpolation => "test fitted minimum",
            _ => "",
        };
        say!(
            out,
            "{:23} {:9.6}  {:9.6}   [{left:.6}, {right:.6}] {decision}",
            trial.phase.as_str(),
            trial.step_size,
            trial.objective_value.expect("sampled cost"),
        );
        previous = trial.working_interval;
    }
    say!(
        out,
        "Line minimum at t = {:.6}. Selected t = {:.8}. Step accepted {}. {} objective evaluations.",
        -slope / curvature,
        search.step_size,
        search.converged,
        search.n_evaluations
    );
    Ok(())
}
