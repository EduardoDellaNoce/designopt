//! See how a restart changes the next step after an overshoot.
//!
//! Both runs minimize `F(x) = (x - 2)**2 / 2 + abs(x)` from zero. The squared
//! term pulls x toward 2. Soft thresholding for the absolute value pulls x
//! toward zero. The convex objective has derivative x - 1 for positive x,
//! so its minimum occurs at x = 1.
//!
//! The fast iterative shrinkage-thresholding algorithm (FISTA) uses momentum.
//! It extrapolates along the last displacement before taking a proximal step.
//! Here the model curvature is 12. This gives a short step of size 1/12 and
//! makes the effect of momentum visible. A unit step would solve this example
//! in one iteration.
//!
//! The view in decision.svg focuses on the first overshoot. Both runs accept step 13 even
//! though it raises F. The function restart rule then drops momentum. The next
//! model starts at the accepted point. Without a restart, momentum carries
//! the next model farther past the minimum. The paths cross again, so the
//! restart does not give a smaller error at every step. See
//! [`designopt_point::proximal_gradient`] for the stopping test.
//!
//! In decision.svg, compare the two paths at step 25. Which point is closer to the minimum?
//! Run `cargo run -p designopt-examples --bin fista` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::composite::{CompositeProblem, prox_l1};
use designopt_point::proximal_gradient::{
    ProximalGradientIteration, ProximalGradientOptions, ProximalGradientRestart,
    ProximalGradientResult, proximal_gradient,
};
use ndarray::{ArrayView1, ArrayView2, array};

/// Change only the restart rule. Check the step size and the analytic minimum.
fn solve(restart: ProximalGradientRestart) -> Result<ProximalGradientResult> {
    let mut smooth = |x: ArrayView1<'_, f64>| Ok(0.5 * (x[0] - 2.0).powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(&x - 2.0);
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1.0, None);
    let mut term = |x: ArrayView1<'_, f64>| Ok(x[0].abs());
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![0.0],
        None,
        Default::default(),
    )?;
    let options = ProximalGradientOptions {
        initial_lipschitz: 12.0,
        restart,
        ..Default::default()
    };
    let result = proximal_gradient(&mut problem, &options, None)?;
    if !result.success || (result.point[0] - 1.0).abs() > 1e-6 {
        return Err(DesignOptError::Numerical(format!(
            "Expected convergence at x = 1 with restart={}. {}",
            restart.as_str(),
            result.message
        )));
    }
    if result.history.len() < 25
        || !result
            .history
            .iter()
            .take(25)
            .enumerate()
            .all(|(i, step)| step.iteration == i + 1 && step.lipschitz == 12.0)
    {
        return Err(DesignOptError::Numerical(
            "The comparison needs the first 25 accepted steps at curvature 12.".into(),
        ));
    }
    Ok(result)
}

/// Check the shared overshoot and compare the two recorded model centers at step 14.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true).read_env(
        "Compare accelerated proximal gradient with and without a restart after an objective rise.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let ordinary = solve(ProximalGradientRestart::None)?;
    let restarted = solve(ProximalGradientRestart::Function)?;
    explain_steps(&out, &ordinary, &restarted)?;

    let path = recorded_path(
        restarted.initial_point.view(),
        restarted.initial_objective_value,
        restarted
            .history
            .iter()
            .map(|s| (s.iteration, s.point.view(), s.objective_value)),
    );
    show_path(
        &out,
        "FISTA with restart",
        &path,
        &PointBounds::unbounded(1)?,
        |p| 0.5 * (p[0] - 2.).powi(2) + p[0].abs(),
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    ordinary: &ProximalGradientResult,
    restarted: &ProximalGradientResult,
) -> Result<()> {
    let before = &restarted.history[11];
    let overshoot = &restarted.history[12];
    let after = &restarted.history[13];
    let continued = &ordinary.history[13];

    // A restart drops extrapolation. Apply the smooth step and then soft thresholding.
    let x = overshoot.point[0];
    let step = after.lipschitz.recip();
    let forward = x - step * (x - 2.);
    let predicted = forward.signum() * (forward.abs() - step).max(0.);
    say!(
        out,
        "After restart the predicted x is {predicted:.6}. Recorded x is {:.6}.",
        after.point[0]
    );
    let same_path = ordinary.history[..13]
        .iter()
        .zip(&restarted.history[..13])
        .all(|(a, b)| a.point == b.point);
    if !((after.point[0] - predicted).abs() < 1e-10
        && same_path
        && before.point[0] < 1.0
        && 1.0 < after.point[0]
        && after.point[0] < overshoot.point[0]
        && overshoot.point[0] < continued.point[0]
        && before.objective_value < overshoot.objective_value
        && !ordinary.history[12].restarted
        && overshoot.restarted
        && after.model_point == overshoot.point
        && continued.model_point[0] > overshoot.point[0]
        && ordinary.history[24].point[0] < 1.0
        && restarted.history[24].point[0] > 1.0)
    {
        return Err(DesignOptError::Numerical(
            "The accepted paths do not show the expected overshoot and restart.".into(),
        ));
    }

    say!(
        out,
        "Both runs accept x = {:.5} at step {}.",
        overshoot.point[0],
        overshoot.iteration
    );
    say!(
        out,
        "F rises from {:.6} to {:.6}.",
        before.objective_value,
        overshoot.objective_value
    );
    for (name, step) in [("Without a restart", continued), ("With a restart", after)] {
        say!(
            out,
            "{name}, step {} starts its model at {:.5} and accepts x = {:.5}.",
            step.iteration,
            step.model_point[0],
            step.point[0]
        );
    }
    say!(out, "Both runs converge to the minimum at x = 1.");
    out.write_svg(
        "decision.svg",
        &restart_svg(&ordinary.history, &restarted.history),
    )?;
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        restarted.status.as_str(),
        restarted.n_iterations,
        restarted.counts.objective
    );
    if out.diagnostics() {
        for step in &restarted.history {
            say!(
                out,
                "Iteration {}   design {}   cost {:.6e}",
                step.iteration,
                step.point,
                step.objective_value
            );
        }
    }
    Ok(())
}

/// Compare accepted coordinates on one scale. The horizontal reference is the analytic minimizer.
fn restart_svg(
    ordinary: &[ProximalGradientIteration],
    restarted: &[ProximalGradientIteration],
) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let blue_text = hex(darker_color(item_color(0), 0.8));
    let purple_text = hex(darker_color(item_color(3), 0.88));
    let ink = "#21364d";
    let title = "After a restart, step 14 moves back toward the minimum";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="940" height="554" viewBox="0 0 940 554">
<title>{title}</title>
<desc>Both runs accept step 13. The circles turn back toward x = 1. The squares continue upward before returning.</desc>
<rect width="940" height="554" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="16">
<text x="470" y="30" font-size="24">{title}</text>
<text x="470" y="60" font-size="18" fill="#354861">Accelerated proximal gradient minimizes F(x) <tspan stroke="#354861" stroke-width="0.65">=</tspan> (x <tspan stroke="#354861" stroke-width="0.65">−</tspan> 2)<tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> / 2 </tspan><tspan stroke="#354861" stroke-width="0.65">+</tspan> |x| from x <tspan stroke="#354861" stroke-width="0.65">=</tspan> 0 with step size 1/12.</text>
<text transform="translate(24 288) rotate(-90)" font-size="19">Accepted coordinate x</text>
<text x="503" y="539" font-size="19">Step</text>"##
    );

    let x = |step: usize| 118.0 + 55.0 * (step as f64 - 11.0);
    let y = |coordinate: f64| 335.0 - 3000.0 * (coordinate - 1.0);
    for tick in (96..=108).step_by(2) {
        let value = f64::from(tick) / 100.0;
        let row = y(value);
        let (color, width) = if tick == 100 {
            ("#708194", 1.8)
        } else {
            ("#dce3eb", 1.0)
        };
        write!(
            svg,
            r#"<path d="M96 {row}H910" stroke="{color}" stroke-width="{width}"/>
<text x="84" y="{}" text-anchor="end">{value:.2}</text>"#,
            row + 5.5
        )
        .unwrap();
    }
    for step in 11..=25 {
        write!(svg, r#"<text x="{}" y="509">{step}</text>"#, x(step)).unwrap();
    }

    // Both branches start at the shared point. Draw its marker only once.
    let mut plotted = 0;
    for (steps, color, dash, shared) in [
        (&ordinary[12..25], purple.as_str(), "9 6", false),
        (&restarted[12..25], blue.as_str(), "none", false),
        (&ordinary[10..13], ink, "none", true),
    ] {
        let mut points = String::new();
        for step in steps {
            write!(points, "{:.2},{:.2} ", x(step.iteration), y(step.point[0])).unwrap();
        }
        write!(svg, r#"<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.2" stroke-dasharray="{dash}" stroke-dashoffset="3" stroke-linejoin="round"/>"#).unwrap();
        for step in steps {
            if step.iteration == 13 && !shared {
                continue;
            }
            let (cx, cy) = (x(step.iteration), y(step.point[0]));
            if color == purple {
                write!(svg, r#"<rect x="{}" y="{}" width="9" height="9" stroke="{color}" stroke-width="2.4" fill="white"/>"#, cx - 4.5, cy - 4.5).unwrap();
            } else {
                let radius = if shared { 7.0 } else { 6.0 };
                write!(svg, r#"<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{color}" stroke="white" stroke-width="1.6"/>"#).unwrap();
            }
            plotted += 1;
        }
    }

    // Leave room for the shared marker at the tip of the annotation.
    let (a, b) = (x(13), y(ordinary[12].point[0]));
    let angle = (b - 151.0).atan2(a - 190.0).to_degrees();
    write!(svg, r##"<g font-size="19">
<text x="515" y="131" text-anchor="start" fill="{purple_text}">Momentum continues</text>
<text x="448" y="240" fill="{blue_text}">Momentum restarts from zero</text>
<text x="407" y="363" font-size="18">Exact minimum at x <tspan stroke="{ink}" stroke-width="0.65">=</tspan> 1</text>
<text x="182" y="117">Step 13 raises F</text>
<text x="182" y="140">Both runs keep it</text>
<g transform="translate({a} {b}) rotate({angle})">
<path d="M-19 0H-{}" stroke="{ink}" stroke-width="1.9"/>
<path d="M-10 0L-21 -4.5V4.5Z"/></g></g></g></svg>"##, (a - 190.0).hypot(b - 151.0)).unwrap();
    SvgPlot {
        svg,
        plotted,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
