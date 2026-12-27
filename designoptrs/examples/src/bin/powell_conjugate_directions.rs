//! See how Powell learns a search direction from two coordinate searches.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin powell_conjugate_directions`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! The objective is `f(x, y) = (x − y)² + (x − 4)² + (y − 4)²`.
//! At fixed x, the vertical derivative vanishes at `y = (x + 4) / 2`.
//! Both the start and the end of the first coordinate sweep lie on this line.
//! Moving along their displacement keeps y optimal as x changes.
//! This makes the displacement conjugate to the vertical direction for this quadratic.
//!
//! Powell repeats the displacement to probe the objective beyond the sweep.
//! The probe helps decide whether to replace the direction of largest decrease.
//! Three equally spaced costs determine a parabola. Its minimum predicts
//! where the subsequent line search will stop. This prediction is exact here.
//! Compare the first two bases in the console output. See
//! [`designopt_point::powell_conjugate_directions`] for the replacement test and its limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::powell_conjugate_directions::{
    PowellConjugateDirectionsIteration, powell_conjugate_directions,
};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::{ObjectiveEvaluation, PointBounds};
use ndarray::{Array1, ArrayView1, array};

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    let (x, y) = (p[0], p[1]);
    (x - y).powi(2) + (x - 4.0).powi(2) + (y - 4.0).powi(2)
}

/// Verify the replacement against the measured decreases and the analytic minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow Powell's first change of search directions on a tilted quadratic.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-2.0, -2.0], array![8.0, 8.0])?;
    let result = powell_conjugate_directions(
        &mut |point: ArrayView1<'_, f64>| Ok(objective(point)),
        array![0.0, 2.0].view(),
        &bounds,
        None,
        &Default::default(),
        None,
    )?;
    explain_steps(&out, &result)?;

    show_path(
        &out,
        "Powell conjugate directions",
        &result.trajectory(),
        &bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::powell_conjugate_directions::PowellConjugateDirectionsResult,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(format!(
            "Expected two direction sets. {}",
            result.message
        )));
    };
    let [horizontal, vertical, diagonal] = first.line_searches.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The first cycle needs three line searches.".into(),
        ));
    };
    let (Some(horizontal), Some(vertical), Some(diagonal), Some(probe_value)) = (
        &horizontal.accepted_evaluation,
        &vertical.accepted_evaluation,
        &diagonal.accepted_evaluation,
        first.extrapolated_objective,
    ) else {
        return Err(DesignOptError::Numerical(
            "Expected three accepted steps and an extension probe.".into(),
        ));
    };

    let horizontal_drop = first.starting_objective_value - horizontal.objective;
    let vertical_drop = horizontal.objective - vertical.objective;
    let displacement = &vertical.point - &first.starting_point;
    // The test uses an equally spaced third point. The solver retains its objective value.
    let probe = &vertical.point + &displacement;
    // The sweep ends at t = 0. Its start and the probe have t = -1 and +1.
    let slope = (probe_value - first.starting_objective_value) / 2.0;
    let curvature = first.starting_objective_value - 2.0 * vertical.objective + probe_value;
    let fraction = -slope / curvature;
    let expected = &vertical.point + fraction * &displacement;
    let next = second.directions.row(1);
    if !(result.success
        && horizontal_drop > vertical_drop
        && first.replaced_direction == Some(0)
        && second.directions.row(0) == first.directions.row(1)
        && (next[1] / next[0] - 0.5).abs() < 1e-7
        && (objective(probe.view()) - probe_value).abs() < 1e-10
        && fraction > 0.0
        && fraction < 1.0
        && (&diagonal.point - &expected).iter().all(|d| d.abs() < 1e-7)
        && result.point.iter().all(|v| (v - 4.0).abs() < 1e-7)
        && first.point == diagonal.point
        && first.point.iter().all(|v| (v - 4.0).abs() < 1e-7))
    {
        return Err(DesignOptError::Numerical("The first cycle must replace the horizontal direction and reach the minimum before the probe.".into()));
    }
    say!(
        out,
        "Minimize f(x, y) = (x − y)² + (x − 4)² + (y − 4)² from {:.2}.",
        first.starting_point
    );
    say!(
        out,
        "The horizontal search reduces f by {horizontal_drop:.2}. The vertical search reduces it by {vertical_drop:.2}."
    );
    say!(
        out,
        "Powell repeats the displacement {displacement:.2} to test {probe:.2}, where f = {probe_value:.2}."
    );
    say!(
        out,
        "The test passes. Powell replaces the horizontal direction, which gave the larger decrease."
    );
    say!(
        out,
        "The line minimum lies {:.1}% of the way from {:.2} to the probe.",
        100.0 * fraction,
        vertical.point
    );
    say!(
        out,
        "The diagonal search reduces f from {:.2} to {:.2} at {:.2}.",
        vertical.objective,
        diagonal.objective,
        diagonal.point
    );
    say!(
        out,
        "Direction rows before the first cycle\n{:.2}",
        first.directions
    );
    say!(
        out,
        "Direction rows before the second cycle\n{:.2}",
        second.directions
    );
    say!(
        out,
        "Final design {:.6}   cost {:.5e}   minimum 0 at (4, 4)",
        result.point,
        objective(result.point.view())
    );
    if out.folder().is_some() {
        out.write_svg(
            "powell_conjugate_directions.svg",
            &cycle_svg(first, horizontal, vertical, &probe, probe_value),
        )?;
    }

    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    Ok(())
}

/// Draw exact contours behind the recorded path. Both axes use 100 pixels per unit.
fn cycle_svg(
    first: &PowellConjugateDirectionsIteration,
    horizontal: &ObjectiveEvaluation,
    vertical: &ObjectiveEvaluation,
    probe: &Array1<f64>,
    probe_value: f64,
) -> SvgPlot {
    let scale = 100.0;
    let x = |v: f64| 145.0 + scale * v;
    let y = |v: f64| 700.0 - scale * v;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let start = point(&first.starting_point);
    let bend = point(&horizontal.point);
    let sweep = point(&vertical.point);
    let end = point(&first.point);
    let extension = point(probe);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let good_text = hex(darker_color(GOOD_COLOR, 0.75));
    let ink = "#12283d";
    let title = "Powell replaces the horizontal search with a diagonal";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="680" viewBox="0 0 900 680">
<title>{title}</title>
<desc>Two coordinate searches define a displacement. Powell repeats it to probe the objective. The diagonal search reaches the minimum before that probe.</desc>
<rect width="900" height="680" fill="white"/>
<defs><clipPath id="plot"><rect x="60" y="90" width="800" height="530"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="34" font-size="25">{title}</text>
<text x="450" y="65" fill="#354861">For each x, the diagonal y <tspan stroke="#354861" stroke-width="0.65">=</tspan> (x <tspan stroke="#354861" stroke-width="0.65">+</tspan> 4) <tspan stroke="#354861" stroke-width="0.65">/</tspan> 2 gives the y that minimizes f(x, y).</text>
<g clip-path="url(#plot)" fill="none" stroke="#a2afbf" stroke-width="1.5">"##
    );
    // Rotate about (4, 4) into coordinates along and across the valley.
    // In these coordinates f = u² + 3v², so each level gives both semiaxes.
    let levels = [
        (1.5_f64, 3.3, 1.0),
        (6.0, 4.4, -1.0),
        (12.0, 2.0, 1.0),
        (24.0, 1.0, 1.0),
        (40.0, 0.0, 1.0),
    ];
    for (level, _, _) in levels {
        write!(
            svg,
            r#"<ellipse transform="translate({} {}) rotate(-45)" rx="{}" ry="{}"/>"#,
            x(4.),
            y(4.),
            scale * level.sqrt(),
            scale * (level / 3.0).sqrt()
        )
        .unwrap();
    }
    svg.push_str(r##"</g><g font-size="16" fill="#526174">"##);
    // At fixed x, f = 1.5(x − 4)² + 2(y − (x + 4)/2)².
    for (level, u, side) in levels {
        let v = (u + 4.0) / 2.0 + side * ((level - 1.5 * (u - 4.0_f64).powi(2)) / 2.0).sqrt();
        write!(svg,r#"<g transform="translate({} {})"><rect x="-14" y="-10" width="28" height="20" fill="white"/><text y="5">{level}</text></g>"#,x(u),y(v)).unwrap();
    }
    svg.push_str(r#"</g><g font-size="17">"#);
    for tick in 0..=7 {
        write!(
            svg,
            r#"<text x="{}" y="642">{tick}</text>"#,
            x(f64::from(tick))
        )
        .unwrap();
    }
    for tick in 1..=6 {
        write!(
            svg,
            r#"<text x="43" y="{}">{tick}</text>"#,
            y(f64::from(tick)) + 5.
        )
        .unwrap();
    }
    write!(
        svg,
        r#"</g>
<text x="460" y="669" font-size="21">x</text>
<text x="19" y="358" font-size="21">y</text>
<path d="M{} {}L{} {}" fill="none" stroke="{purple}" stroke-width="3" stroke-dasharray="10 7"/>"#,
        start.0, start.1, extension.0, extension.1
    )
    .unwrap();
    let angle = (sweep.1 - start.1).atan2(sweep.0 - start.0).to_degrees();
    for (from, to, label) in [
        (start, sweep, "Sweep displacement"),
        (end, extension, "Repeat displacement"),
    ] {
        write!(
            svg,
            r#"<g transform="translate({} {}) rotate({angle})">
<rect x="-94" y="-36" width="188" height="25" fill="white"/>
<text y="-17" fill="{purple}">{label}</text></g>"#,
            (from.0 + to.0) / 2.,
            (from.1 + to.1) / 2.
        )
        .unwrap();
    }
    for ((a, b), (c, d), color) in [
        (start, bend, &blue),
        (bend, sweep, &blue),
        (sweep, end, &green),
    ] {
        let angle = (d - b).atan2(c - a).to_degrees();
        write!(
            svg,
            r#"<path d="M{a} {b}L{c} {d}" stroke="{color}" stroke-width="4"/>
<path transform="translate({c} {d}) rotate({angle})" d="M-9 0L-25 -7V7Z" fill="{color}"/>"#
        )
        .unwrap();
    }
    for ((u, v), color) in [(start, ink), (bend, &blue), (sweep, &blue), (end, &green)] {
        write!(
            svg,
            r#"<circle cx="{u}" cy="{v}" r="7" stroke="white" stroke-width="1.6" fill="{color}"/>"#
        )
        .unwrap();
    }
    write!(svg,r#"<path transform="translate({} {})" d="M0 -9L9 0L0 9L-9 0Z" fill="white" stroke="{purple}" stroke-width="3"/>"#,extension.0,extension.1).unwrap();
    for ((u, v), label, value, color, dx, dy, width) in [
        (
            start,
            "Start",
            first.starting_objective_value,
            ink,
            0.,
            32.,
            72.,
        ),
        (bend, "x search", horizontal.objective, &blue, 0., 32., 80.),
        (
            sweep,
            "y search",
            vertical.objective,
            &blue,
            -35.,
            -48.,
            80.,
        ),
        (
            end,
            "Line minimum",
            first.objective_value,
            &good_text,
            66.,
            32.,
            130.,
        ),
        (
            extension,
            "Extension probe",
            probe_value,
            &purple,
            0.,
            -50.,
            144.,
        ),
    ] {
        let relation = if value > 0.0 && value < 0.005 {
            "≈"
        } else {
            "="
        };
        let value = format!("{value:.2}");
        let value = value.trim_end_matches('0').trim_end_matches('.');
        write!(svg,r#"<g transform="translate({} {})" fill="{color}">
<rect x="{}" y="-16" width="{width}" height="21" fill="white"/>
<rect x="-32" y="4" width="64" height="24" fill="white"/>
<text>{label}</text><text y="23">f <tspan stroke="{color}" stroke-width="0.65">{relation}</tspan> {value}</text></g>"#,u+dx,v+dy,-width/2.).unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 5,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
