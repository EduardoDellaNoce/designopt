//! See why Broyden's two updates can predict different zeros from the same observation.
//!
//! The residuals are `F₁ = u + u² - 1` and `F₂ = v - u² - 1`.
//! At the origin the Jacobian is the identity. Both methods step to (1, 1).
//! This step `s = (1, 1)` changes the residual by `y = (2, 0)`.
//!
//! The direct update makes the smallest change to the Jacobian B that gives
//! `B s = y`. The inverse update makes the smallest change to H that gives
//! `H y = s`. One pair of vectors leaves room for different predictions in
//! other directions. See [`designopt_point::broyden`] for the two formulas.
//!
//! Both second steps follow `v = 2 - u`. Here `F₂ = -F₁`, so one curve shows
//! where both residuals vanish. Each straight line shows a model prediction
//! from the shared point to its next trial. Both solvers accept their full steps.
//! The names "good" and "bad" identify the direct and inverse formulas.
//!
//! Compare the second predictions in `decision.svg`. Follow the direct update in `progress.svg`.
//! Run `cargo run -p designopt-examples --bin broyden` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::EquationProblem;
use designopt_point::PointBounds;
use designopt_point::broyden::{BroydenIteration, BroydenOptions, BroydenUpdate, broyden};
use ndarray::{Array1, ArrayView1, array};

/// Evaluate the system for both the solver and the residual curve.
fn residual(u: f64, v: f64) -> Array1<f64> {
    array![u + u * u - 1.0, v - u * u - 1.0]
}

/// Check the common observation, both model predictions and the final root.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare the second steps of Broyden's direct and inverse updates.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut equations = |x: ArrayView1<'_, f64>| Ok(residual(x[0], x[1]));
    let mut jacobian =
        |x: ArrayView1<'_, f64>| Ok(array![[1.0 + 2.0 * x[0], 0.0], [-2.0 * x[0], 1.0]]);
    let mut problem = EquationProblem::new(
        &mut equations,
        array![0.0, 0.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let direct = broyden(&mut problem, &BroydenOptions::default(), None)?;
    let inverse = broyden(
        &mut problem,
        &BroydenOptions {
            update: BroydenUpdate::Bad,
            ..Default::default()
        },
        None,
    )?;

    // Adding the two equations gives u + v = 2. Solve the first for the positive u.
    explain_steps(&out, &direct, &inverse)?;

    let path = recorded_path(
        direct.initial_point.view(),
        direct.initial_objective_value,
        direct
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(
        &out,
        "Broyden, direct update",
        &path,
        &PointBounds::unbounded(2)?,
        |x| {
            residual(x[0], x[1])
                .iter()
                .map(|r| r.abs())
                .fold(0., f64::max)
        },
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    direct: &designopt_point::equations::EquationResult<BroydenIteration>,
    inverse: &designopt_point::equations::EquationResult<BroydenIteration>,
) -> Result<()> {
    let root = (5.0_f64.sqrt() - 1.0) / 2.0;
    for (name, result) in [("Direct", direct), ("Inverse", inverse)] {
        let error = residual(result.point[0], result.point[1]);
        say!(
            out,
            "{name}   {} after {} steps and {} residual evaluations. Residuals {error:.3e}",
            result.status.as_str(),
            result.n_iterations,
            result.counts.objective
        );
        if !result.success
            || !error.iter().all(|e| e.abs() <= 1e-8)
            || result.history.len() < 2
            || (result.point[0] - root).abs() > 1e-8
            || (result.point[1] - (2.0 - root)).abs() > 1e-8
        {
            return Err(DesignOptError::Numerical(format!(
                "Expected at least two steps and the positive root. {}",
                result.message
            )));
        }
    }
    let (first, second) = (&direct.history[0], &direct.history[1]);
    let (shared, alternative) = (&inverse.history[0], &inverse.history[1]);
    let step = &first.point - &first.starting_point;
    let change = &first.residuals - &residual(first.starting_point[0], first.starting_point[1]);
    let b = second.model.as_ref().expect("retained Jacobian");
    let h = alternative.model.as_ref().expect("retained inverse");
    let small = |x: Array1<f64>| x.iter().all(|v| v.abs() < 1e-12);
    if !(first.updated
        && shared.updated
        && small(&first.point - &shared.point)
        && small(&step - &array![1.0, 1.0])
        && small(&change - &array![2.0, 0.0])
        && small(b.dot(&step) - &change)
        && small(h.dot(&change) - &step))
    {
        return Err(DesignOptError::Numerical(
            "Both models must fit the first step and its residual change.".into(),
        ));
    }
    // A unit multiplier makes each accepted endpoint the zero of its linear model.
    if !(second.step_size == 1.0
        && alternative.step_size == 1.0
        && small(b.dot(&second.search_direction) + &first.residuals)
        && small(h.dot(&shared.residuals) + &alternative.search_direction)
        && (second.point.sum() - 2.0).abs() < 1e-12
        && (alternative.point.sum() - 2.0).abs() < 1e-12
        && (second.point[0] - alternative.point[0]).abs() > 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "The two full steps must predict different zeros along u + v = 2.".into(),
        ));
    }

    say!(
        out,
        "The shared step {step:.1} changes the residual by {change:.1}."
    );
    for (name, trial) in [("Jacobian", second), ("Inverse", alternative)] {
        say!(
            out,
            "{name} update predicts a zero at {:.3}. The actual residual there is {:.3}.",
            trial.point,
            trial.residuals
        );
    }
    say!(out, "Both methods reach the root {:.8}.", direct.point);
    out.write_svg(
        "decision.svg",
        &predictions(first, second, alternative, root),
    )?;
    Ok(())
}

/// Compare the two recorded model zeros with the exact residual along the second steps.
fn predictions(
    first: &BroydenIteration,
    direct: &BroydenIteration,
    inverse: &BroydenIteration,
    root: f64,
) -> SvgPlot {
    let x = |u: f64| 130.0 + 705.0 * u;
    let y = |value: f64| 320.0 - 190.0 * value;
    let start = x(first.point[0]);
    let height = y(first.residuals[0]);
    let left = x(direct.point[0]);
    let middle = x(inverse.point[0]);
    let zero = x(root);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.88));
    let purple = hex(darker_color(item_color(3), 0.78));
    let ink = "#12283d";
    let minus = r##"<tspan stroke="#12283d" stroke-width="0.65">−</tspan>"##;
    let plus = r##"<tspan stroke="#12283d" stroke-width="0.65">+</tspan>"##;
    let equals = r##"<tspan stroke="#12283d" stroke-width="0.65">=</tspan>"##;
    let title = "Broyden’s two updates predict different zeros";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="620" viewBox="0 0 900 620">
<title>{title}</title>
<desc>The two linear models fit the same first step. Both predict a zero to the left of the actual root on the line u + v = 2.</desc>
<rect width="900" height="620" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="33" font-size="25">{title}</text>
<text x="450" y="66">Both models start from the identity. Step s {equals} (1, 1) changes the residual by y {equals} (2, 0).</text>
<text x="840" y="104" text-anchor="end">The first step reaches (u, v) {equals} (1, 1)</text>
<text transform="translate(24 320) rotate(-90)" font-size="19">First residual F<tspan dy="4" font-size="14">1</tspan><tspan dy="-4"> or model prediction</tspan></text>
<text x="482" y="599" font-size="19">Coordinate u along v {equals} 2 {minus} u, where F<tspan dy="4" font-size="14">2</tspan><tspan dy="-4"> {equals} {minus}F</tspan><tspan dy="4" font-size="14">1</tspan></text>
<path d="M92 320H862" stroke="#99a9b9" stroke-width="1.5"/>
<g font-size="16">"##
    );
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] {
        write!(svg, r#"<text x="{}" y="561">{tick}</text>"#, x(tick)).unwrap();
    }
    for tick in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        let label = tick.to_string().replace('-', minus);
        write!(
            svg,
            r#"<text x="80" y="{}" text-anchor="end">{label}</text>"#,
            y(tick) + 5.0
        )
        .unwrap();
    }

    // Sample the equation itself. Only the two straight segments represent predictions.
    svg.push_str(r#"</g><g stroke-width="3.5" fill="none"><polyline points=""#);
    for i in 0..=200 {
        let u = first.point[0] * f64::from(i) / 200.0;
        write!(svg, "{:.2},{:.2} ", x(u), y(residual(u, 2.0 - u)[0])).unwrap();
    }
    write!(
        svg,
        r##"" stroke="{ink}"/>
<path d="M{start} {height}L{left} 320" stroke="{blue}"/>
<path d="M{start} {height}L{middle} 320" stroke="{purple}" stroke-dasharray="10 6"/></g>
<path d="M{middle} 320m-15 5L388 345" stroke="#647587" stroke-width="1.5"/>
<g stroke="white" stroke-width="1.8">
<circle cx="{start}" cy="{height}" r="7"/>
<circle cx="{zero}" cy="320" r="7"/>
<path transform="translate({left} 320)" d="M-7 -7H7V7H-7Z" fill="{blue}"/>
<path transform="translate({middle} 320)" d="M0 -10L10 0L0 10L-10 0Z" fill="{purple}"/></g>
<g fill="{blue}">
<text x="255" y="183">Smallest change to Jacobian B</text>
<text x="255" y="208">with B s <tspan stroke="{blue}" stroke-width="0.65">=</tspan> y</text>
<text x="255" y="233">Predicted zero at u <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {:.0}</text></g>
<g fill="{purple}">
<text x="248" y="366">Smallest change to inverse Jacobian H</text>
<text x="248" y="391">with H y <tspan stroke="{purple}" stroke-width="0.65">=</tspan> s</text>
<text x="248" y="416">Predicted zero at u <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {:.1}</text></g>
<text x="578" y="346" text-anchor="start">Root near u {equals} {root:.3}</text>
<text x="302" y="516">Actual F<tspan dy="4" font-size="14">1</tspan><tspan dy="-4"> {equals} u {plus} u</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> {minus} 1</tspan></text>
</g></svg>"##,direct.point[0],inverse.point[0]
    ).unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
