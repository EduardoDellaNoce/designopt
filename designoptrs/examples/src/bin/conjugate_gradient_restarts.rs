//! See why Powell's restart changes the second conjugate-gradient step.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin conjugate_gradient_restarts`.
//! A plain run saves `Console Output.txt` and `conjugate_gradient_restarts.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save` to check
//! the calculation without writing files. Use `--help` for all options.
//!
//! Both runs minimize `f(x) = x1² / 4 + x2²` from (2, 0.5) with analytic gradients and
//! the Fletcher-Reeves formula. An exact first line search would make the next gradient
//! perpendicular to the previous one. A strong Wolfe search allows a nonzero slope.
//!
//! The left panel holds the current gradient g1 fixed. The shaded band contains the
//! previous gradients g0 for which `|g0 · g1| < 0.2 (g1 · g1)`. Powell's rule restarts at
//! or outside the edges. This sets the weight of the previous direction to zero.
//! The right panel shows both accepted paths on objective contours. Each multiplier is
//! one, so the second arrows show exactly how the restart changes the direction.
//! Both runs stop after two steps. The restart need not give the larger decrease.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, ConjugateGradientRestart, GradientCallbacks, GradientIteration,
    LocalOptions, conjugate_gradient,
};
use designopt_point::line_search::{LineSearchOptions, WolfeAcceptance};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};

/// Change only the restart rule. Check that the line search accepts unit multipliers.
fn two_steps(restart: ConjugateGradientRestart) -> Result<[GradientIteration; 2]> {
    let result = conjugate_gradient(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) / 4.0 + x[1].powi(2)),
        array![2.0, 0.5].view(),
        &PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?,
        &ConjugateGradientOptions {
            local: LocalOptions {
                max_iterations: 2,
                line_search: LineSearchOptions::StrongWolfe(Default::default()),
                ..Default::default()
            },
            restart,
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(array![0.5 * x[0], 2.0 * x[1]])),
            ..Default::default()
        },
        None,
    )?;
    if result.status != OptimizationStatus::MaxIterations
        || !result.history.iter().all(|step| {
            step.step_size == 1.0
                && step.step_accepted
                && !step.descent_fallback
                && step
                    .line_search
                    .as_ref()
                    .and_then(|line| line.acceptance_condition)
                    == Some(WolfeAcceptance::StrongWolfe)
        })
    {
        return Err(DesignOptError::Numerical(format!(
            "Expected strong Wolfe unit steps with restart={}. {}",
            restart.as_str(),
            result.message
        )));
    }
    result.history.try_into().map_err(|_| {
        DesignOptError::Numerical("The comparison needs exactly two steps per run.".into())
    })
}

/// Compare the two recorded directions with the restart test and the analytic endpoints.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare two conjugate-gradient steps with and without Powell's restart.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let [first, ordinary] = two_steps(ConjugateGradientRestart::None)?;
    let [shared, restarted] = two_steps(ConjugateGradientRestart::Powell)?;
    let g0 = first.gradient.as_ref().expect("retained gradient");
    let g1 = ordinary.gradient.as_ref().expect("retained gradient");
    let ratio = g0.dot(g1).abs() / g1.dot(g1);
    let beta = ordinary
        .effective_coefficient
        .expect("conjugate-gradient step");
    if !(first.point == shared.point
        && ordinary.gradient == restarted.gradient
        && (ratio - 0.4).abs() < 1e-12
        && !ordinary.restarted
        && restarted.restarted
        && ordinary.conjugacy_coefficient == restarted.conjugacy_coefficient
        && (beta - 5.0 / 8.0).abs() < 1e-12
        && restarted.effective_coefficient == Some(0.0)
        && ordinary.point.iter().all(|x| (x + 0.125).abs() < 1e-12)
        && restarted.point == array![0.5, 0.5]
        && ordinary.objective_value < restarted.objective_value)
    {
        return Err(DesignOptError::Numerical(
            "The two steps disagree with the analytic Powell restart example.".into(),
        ));
    }
    say!(
        out,
        "Both runs move from {:.3} to {:.3}.",
        first.starting_point,
        first.point
    );
    say!(out, "The gradients are g0 = {g0:.3} and g1 = {g1:.3}.");
    say!(
        out,
        "Powell restarts because |g0 · g1| / (g1 · g1) = {ratio:.2} >= 0.20."
    );
    for (name, step) in [("No restart", &ordinary), ("Powell restart", &restarted)] {
        say!(
            out,
            "{name}: beta = {:.3}, direction = {:.3}, point = {:.3}, f = {:.6}",
            step.effective_coefficient.expect("conjugate-gradient step"),
            step.search_direction.as_ref().expect("retained direction"),
            step.point,
            step.objective_value
        );
    }
    say!(out, "Both runs reached the two-step limit.");
    if out.folder().is_some() {
        out.write_svg(
            "conjugate_gradient_restarts.svg",
            &restart_svg(&first, &ordinary, &restarted, ratio),
        )?;
    }
    out.finish()
}

/// Map a vector to screen coordinates relative to the origin of its panel.
fn position(point: &Array1<f64>) -> (f64, f64) {
    (120.0 * point[0], -120.0 * point[1])
}

/// Keep the tip exactly at the measured endpoint. The shaft ends under the arrowhead.
fn arrow(svg: &mut String, (x, y): (f64, f64), end: (f64, f64), color: &str) {
    let (dx, dy) = (end.0 - x, end.1 - y);
    let angle = dy.atan2(dx).to_degrees();
    let length = dx.hypot(dy);
    write!(
        svg,
        r#"<g transform="translate({x} {y}) rotate({angle})">
<path d="M0 0H{}" stroke="{color}" stroke-width="3"/>
<path transform="translate({length} 0)" d="M0 0L-11 -5V5Z" fill="{color}"/></g>"#,
        length - 9.0
    )
    .unwrap();
}

/// Both panels use 120 pixels per unit. Their horizontal origins differ.
fn axes(
    svg: &mut String,
    left: i32,
    ticks: std::ops::RangeInclusive<i32>,
    x_label: &str,
    y_label: &str,
) {
    let label = |i: i32| {
        (f64::from(i) / 2.0).to_string().replace(
            '-',
            r##"<tspan stroke="#21364d" stroke-width="0.5">−</tspan>"##,
        )
    };
    let center = left + 192;
    let right = left + 384;
    for i in ticks {
        let x = 60 * i;
        let color = if i == 0 { "#a5b2bf" } else { "#e2e8ef" };
        write!(
            svg,
            r#"<path d="M{x} -150V150" stroke="{color}"/><text x="{x}" y="170">{}</text>"#,
            label(i)
        )
        .unwrap();
    }
    for i in -2..=2 {
        let y = -60 * i;
        let color = if i == 0 { "#a5b2bf" } else { "#e2e8ef" };
        write!(svg,r#"<path d="M{left} {y}H{right}" stroke="{color}"/><text x="{}" y="{}" text-anchor="end">{}</text>"#,left-9,y+5,label(i)).unwrap();
    }
    write!(
        svg,
        r#"<text x="{center}" y="195" font-size="16">{x_label}</text>
<text transform="translate({} 0) rotate(-90)" font-size="16">{y_label}</text>"#,
        left - 44
    )
    .unwrap();
}

/// Draw the Powell threshold in gradient space and the accepted arrows in design space.
fn restart_svg(
    first: &GradientIteration,
    ordinary: &GradientIteration,
    restarted: &GradientIteration,
    ratio: f64,
) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let ink = "#21364d";
    let title = "How a Powell restart changes the second conjugate-gradient step";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="940" height="520" viewBox="0 0 940 520">
<title>{title}</title>
<desc>The previous gradient lies outside the no-restart band. The restart points along the negative current gradient.</desc>
<rect width="940" height="520" fill="white"/>
<defs><clipPath id="contours"><rect x="-96" y="-150" width="384" height="300"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="15">
<text x="470" y="27" font-size="21">{title}</text>
<g font-size="17">
<text x="252" y="56">The ratio exceeds Powell's restart threshold</text>
<text x="722" y="56">A restart drops the previous direction</text>
</g>
<g font-size="16" fill="#354861">
<text x="252" y="80">|g<tspan dy="3" font-size="12">0</tspan><tspan dy="-3"> · g</tspan><tspan dy="3" font-size="12">1</tspan><tspan dy="-3">| / ‖g</tspan><tspan dy="3" font-size="12">1</tspan><tspan dy="-3">‖</tspan><tspan dy="-6" font-size="12">2</tspan><tspan dy="6"> = {ratio:.2} &gt; 0.20</tspan></text>
<text x="722" y="80">d<tspan dy="3" font-size="12">1</tspan><tspan dy="-3"> = </tspan><tspan stroke="#21364d" stroke-width="0.35">−</tspan><tspan>g</tspan><tspan dy="3" font-size="12">1</tspan><tspan dy="-3"> + β d</tspan><tspan dy="3" font-size="12">0</tspan><tspan dy="-3">,   step length α = 1</tspan></text>
</g>
<g transform="translate(252 246)">"##
    );
    axes(
        &mut svg,
        -192,
        -3..=3,
        "First gradient component",
        "Second gradient component",
    );
    let g0 = first.gradient.as_ref().expect("retained gradient");
    let g1 = ordinary.gradient.as_ref().expect("retained gradient");
    // The center line is perpendicular to g1. The two edges satisfy |g0 · g1| = 0.2 (g1 · g1).
    let slope = -g1[0] / g1[1];
    let angle = -slope.atan().to_degrees();
    let rise = 192.0 * slope;
    let half_width = 120.0 * 0.2 * g1.dot(g1) / g1[1].abs();
    let (a, b) = (rise - half_width, rise + half_width);
    write!(svg,r##"<path d="M-192 {a}L192 -{b}V-{a}L-192 {b}Z" fill="#dfebf6" fill-opacity="0.88"/>
<path d="M-192 {a}L192 -{b} M-192 {b}L192 -{a}" fill="none" stroke="{blue}" stroke-width="1.5" stroke-dasharray="7 5"/>
<text transform="translate(-97 48.5) rotate({angle})" y="5" fill="#28537c">No restart if g<tspan dy="3" font-size="12">0</tspan><tspan dy="-3"> ends here</tspan></text>"##).unwrap();
    let previous = position(g0);
    let current = position(g1);
    arrow(&mut svg, (0.0, 0.0), previous, ink);
    arrow(&mut svg, (0.0, 0.0), current, &purple);
    write!(
        svg,
        r##"<text x="{}" y="{}" text-anchor="end">Previous g<tspan dy="3" font-size="12">0</tspan></text>
<text x="{}" y="{}" text-anchor="start" fill="{purple}">Current g<tspan dy="3" font-size="12">1</tspan></text></g>
<g transform="translate(626 246)">"##,
        previous.0 - 12.0,
        previous.1 - 4.0,
        current.0 + 10.0,
        current.1 - 5.0
    )
    .unwrap();
    axes(
        &mut svg,
        -96,
        -1..=4,
        r#"Design variable x<tspan dy="3" font-size="12">1</tspan>"#,
        r#"Design variable x<tspan dy="3" font-size="12">2</tspan>"#,
    );
    // Each level f has horizontal radius 2 sqrt(f) and vertical radius sqrt(f).
    svg.push_str(
        r##"<g clip-path="url(#contours)" fill="none" stroke="#b8c5d4" stroke-width="1.1">"##,
    );
    for level in [0.06_f64, 0.15, 0.3, 0.5, 0.8, 1.25, 1.8] {
        let radius = 120.0 * level.sqrt();
        write!(svg, r#"<ellipse rx="{}" ry="{radius}"/>"#, 2.0 * radius).unwrap();
    }
    let start = position(&first.starting_point);
    let shared = position(&first.point);
    let keep = position(&ordinary.point);
    let reset = position(&restarted.point);
    write!(
        svg,
        r#"</g><path d="M-4 -4L4 4M-4 4L4 -4" stroke="{ink}" stroke-width="2"/>
<circle cx="{}" cy="{}" r="4" fill="{ink}"/>"#,
        start.0, start.1
    )
    .unwrap();
    arrow(&mut svg, start, shared, ink);
    arrow(&mut svg, shared, keep, &blue);
    arrow(&mut svg, shared, reset, &purple);
    let beta = ordinary
        .effective_coefficient
        .expect("conjugate-gradient step");
    let weight = restarted
        .effective_coefficient
        .expect("conjugate-gradient step");
    write!(svg,r#"<g stroke="white" stroke-width="4" stroke-linejoin="round" paint-order="stroke fill">
<text x="-5" y="-11" text-anchor="end">Minimum</text>
<text x="{}" y="{}">Start</text>
<text x="{}" y="{}">After step d<tspan dy="3" font-size="12">0</tspan></text>
<g transform="translate({} {})" fill="{blue}">
<rect x="-37" y="13" width="74" height="35" fill="white" stroke="none"/>
<text y="25">No restart</text><text y="43">β = {beta:.3}</text></g>
<g transform="translate({} {})" fill="{purple}">
<rect x="-56" y="-48" width="112" height="37" fill="white" stroke="none"/>
<text y="-36">Powell restart</text><text y="-17">β = {weight}, d<tspan dy="3" font-size="12">1</tspan><tspan dy="-3"> = </tspan><tspan stroke="{purple}" stroke-width="0.35">−</tspan><tspan>g</tspan><tspan dy="3" font-size="12">1</tspan></text></g>
</g></g>
<text x="470" y="476" font-size="16">When gradients depart from orthogonality, the previous direction may no longer help.</text>
<text x="470" y="502" font-size="16">Contours show f(x) = x<tspan dy="3" font-size="12">1</tspan><tspan dy="-9" font-size="12">2</tspan><tspan dy="6"> / 4 + x</tspan><tspan dy="3" font-size="12">2</tspan><tspan dy="-9" font-size="12">2</tspan><tspan dy="6">. Step one lowers f from 1.25 to 0.50. Step two lowers f more without a restart.</tspan></text>
</g></svg>"#,start.0,start.1-13.0,shared.0,shared.1+26.0,keep.0-10.0,keep.1+8.0,reset.0,reset.1).unwrap();
    SvgPlot {
        svg,
        plotted: 5,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
