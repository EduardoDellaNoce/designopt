//! See why implicit filtering halves the spacing between samples.
//!
//! With z = x - 0.5, the cost is z^2 + 0.04 sin(10 pi z). Each stencil samples
//! one point a distance h to each side of the center on this unit interval.
//! The line through the samples gives the central difference slope.
//! The solver compares each sample with the center.
//!
//! The wide stencil spans three full waves. Its samples have equal heights, both
//! above the center. This stencil failure makes the solver halve the step.
//! The narrower stencil estimates a negative slope. Its right sample gives a
//! lower value than either line search trial and becomes the new center.
//!
//! On `[0.6, 0.65]`, the derivative changes from negative to positive.
//! The second derivative is positive there, so bisection locates the unique local minimum.
//! The curve in decision.svg shows values between samples. The first two stencils miss
//! the deeper trough just left of the center. Even a failure at the minimum scale
//! cannot certify a global minimum. See [`designopt_point::implicit_filtering`].
//!
//! Compare the slopes of the first two stencils. What happens to the sign when the spacing halves?
//! Run `cargo run -p designopt-examples --bin implicit_filtering` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::implicit_filtering::{
    ImplicitFilteringIteration, ImplicitFilteringOptions, implicit_filtering,
};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{ArrayView1, array};

/// Superimpose a sine wave on a quadratic trend.
fn objective(x: f64) -> f64 {
    let offset = x - 0.5;
    offset.powi(2) + 0.04 * (10.0 * PI * offset).sin()
}

/// Solve the problem and check the first two stencils and the final stopping decision.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Compare two implicit filtering stencils on a rippled quadratic.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let options = ImplicitFilteringOptions {
        initial_scale: 0.3,
        retain_stencil: true,
        ..Default::default()
    };
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let result = implicit_filtering(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x[0])),
        array![0.5].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    explain_steps(&out, &options, &result)?;

    show_path(
        &out,
        "Implicit filtering",
        &result.trajectory(),
        &bounds,
        |p| objective(p[0]),
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &ImplicitFilteringOptions,
    result: &designopt_point::implicit_filtering::ImplicitFilteringResult,
) -> Result<()> {
    let [wide, narrow, .., last] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    if !(result.success && last.stencil_failure && last.scale == options.minimum_scale) {
        return Err(DesignOptError::Numerical(
            "The solve must reach a stencil failure at the minimum scale.".into(),
        ));
    }
    let values = wide.stencil_objectives.as_ref().expect("retained merits");
    let points = narrow.stencil_points.as_ref().expect("retained probes");
    if !(wide.stencil_failure
        && values.iter().all(|&f| f > wide.objective_value)
        && wide.gradient[0].abs() < 1e-12
        && narrow.scale == wide.scale / 2.0
        && narrow.starting_point == wide.point
        && narrow.gradient[0] < 0.0
        && narrow.line_search_evaluations == 2
        && narrow.step_size == 0.0
        && narrow.point[0] == points[[1, 0]]
        && narrow.objective_value < wide.objective_value)
    {
        return Err(DesignOptError::Numerical(
            "The narrower stencil must improve the center at its right sample.".into(),
        ));
    }

    say!(
        out,
        "The center at x = {} has value {}.",
        wide.point[0],
        wide.objective_value
    );
    say!(
        out,
        "Both samples at h = {} are higher. The solver halves the step.",
        wide.scale
    );
    say!(
        out,
        "At h = {}, the slope is {:.4}. The solver accepts x = {} with value {:.4}.",
        narrow.scale,
        narrow.gradient[0],
        narrow.point[0],
        narrow.objective_value
    );
    say!(
        out,
        "At h = {}, neither sample improves x = {:.6}.",
        last.scale,
        last.point[0]
    );
    for step in [wide, narrow] {
        let values = step.stencil_objectives.as_ref().expect("retained samples");
        let slope = (values[1] - values[0]) / (2. * step.scale);
        say!(
            out,
            "Spacing {}. Difference slope {slope:.6}. Recorded {:.6}.",
            step.scale,
            step.gradient[0]
        );
    }
    // The derivative increases across this trough. Bisect its zero as a separate check.
    let (mut left, mut right) = (0.6, 0.65);
    for _ in 0..32 {
        let midpoint = (left + right) / 2.;
        let offset = midpoint - 0.5;
        if 2. * offset + 0.4 * PI * (10. * PI * offset).cos() < 0. {
            left = midpoint;
        } else {
            right = midpoint;
        }
    }
    let distance = (result.point[0] - (left + right) / 2.).abs();
    say!(
        out,
        "Local minimum near {left:.7}. Distance {distance:.3e}. A lower cost at x = 0.45 is {:.5}.",
        objective(0.45)
    );
    if !(distance < options.minimum_scale && objective(result.point[0]) > objective(0.45)) {
        return Err(DesignOptError::Numerical(
            "Expected the local minimum in the right trough.".into(),
        ));
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &stencils_svg(wide, narrow))?;
    }
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    if out.diagnostics() {
        for step in &result.history {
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

/// Draw the objective separately from the sample pairs that determine the slopes.
fn stencils_svg(wide: &ImplicitFilteringIteration, narrow: &ImplicitFilteringIteration) -> SvgPlot {
    let x = |p: f64| 89.0 + 1100.0 * (p - 0.17);
    let y = |f: f64| 390.0 - 2100.0 * f;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let green_text = hex(darker_color(GOOD_COLOR, 0.75));
    let ink = "#12283d";
    let gray = "#53677b";
    let title = "Halving the stencil step reveals a lower point";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="570" viewBox="0 0 900 570">
<title>{title}</title><desc>Each line connects two samples on the gray objective curve. Only the right sample of the narrow stencil lies below the center value.</desc>
<rect width="900" height="570" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="32" font-size="25">{title}</text>
<text x="450" y="60" fill="#354861">Each line gives a central-difference slope. Both wide samples lie above the center.</text>
<g font-size="16">"##
    );
    for tick in [0.2, 0.35, 0.5, 0.65, 0.8] {
        write!(svg, r#"<text x="{}" y="522">{tick:.2}</text>"#, x(tick)).unwrap();
    }
    for tick in [-0.03, 0.0, 0.03, 0.06, 0.09, 0.12] {
        let label = format!("{tick:.2}").replace(
            '-',
            &format!(r#"<tspan stroke="{ink}" stroke-width="0.65">−</tspan>"#),
        );
        write!(
            svg,
            r#"<text x="78" y="{}" text-anchor="end">{label}</text>"#,
            y(tick) + 5.0
        )
        .unwrap();
    }
    let (cx, cy) = (x(wide.point[0]), y(wide.objective_value));
    write!(
        svg,
        r##"</g>
<text x="485" y="553">Design variable x</text>
<text transform="translate(21 295) rotate(-90)">Objective f(x)</text>
<path d="M89 {cy}H881" stroke="#95a3b2" stroke-width="1.6" stroke-dasharray="7 5"/>
<text x="122" y="380" text-anchor="start" fill="#435870">Center value</text>
<polyline fill="none" stroke="{gray}" stroke-width="2.7" points=""##
    )
    .unwrap();
    let mut trough = (0.17, objective(0.17));
    for i in 0..=900 {
        let p = 0.17 + 0.72 * f64::from(i) / 900.0;
        let f = objective(p);
        write!(svg, "{:.2},{:.2} ", x(p), y(f)).unwrap();
        if f < trough.1 {
            trough = (p, f);
        }
    }
    write!(
        svg,
        r#""/>
<text x="122" y="445" text-anchor="start" fill="{gray}">Missed by both stencils</text>
<path d="M318 444L{} {}" fill="none" stroke="{gray}" stroke-width="1.6"/>
<circle cx="{}" cy="{}" r="4" fill="{gray}"/>"#,
        x(trough.0),
        y(trough.1),
        x(trough.0),
        y(trough.1)
    )
    .unwrap();

    for (record, color) in [(wide, &blue), (narrow, &purple)] {
        let points = record.stencil_points.as_ref().expect("retained probes");
        let values = record.stencil_objectives.as_ref().expect("retained merits");
        let (a, b) = (x(points[[0, 0]]), y(values[0]));
        let (c, d) = (x(points[[1, 0]]), y(values[1]));
        write!(
            svg,
            r#"<path d="M{a} {b}L{c} {d}" stroke="{color}" stroke-width="3.5"/>"#
        )
        .unwrap();
        if record.stencil_failure {
            write!(
                svg,
                r#"<circle cx="{a}" cy="{b}" r="9" fill="{blue}" stroke="white" stroke-width="2"/>
<circle cx="{c}" cy="{d}" r="9" fill="{blue}" stroke="white" stroke-width="2"/>
<text x="{cx}" y="182" fill="{blue}" font-size="20">Wide stencil, h <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {:.2}, slope 0</text>"#,
                record.scale
            )
            .unwrap();
        } else {
            write!(
                svg,
                r#"<rect x="{}" y="{}" width="18" height="18" fill="{purple}" stroke="white" stroke-width="2"/>
<rect x="{}" y="{}" width="22" height="22" fill="white" stroke="{purple}" stroke-width="2.5"/>
<text x="494" y="255" fill="{purple}" font-size="20">Narrow stencil, h <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {:.2}, slope <tspan stroke="{purple}" stroke-width="0.65">−</tspan>{:.4}</text>
<path d="M426 264L{} {}" stroke="{purple}" stroke-width="1.8"/>"#,
                a - 9.0, b - 9.0, c - 11.0, d - 11.0, record.scale, -record.gradient[0],
                (2.0 * a + c) / 3.0, (2.0 * b + d) / 3.0
            ).unwrap();
        }
    }
    let (ax, ay) = (x(narrow.point[0]), y(narrow.objective_value));
    let accepted = format!("{:.4}", narrow.objective_value).replace(
        '-',
        &format!(r#"<tspan stroke="{green_text}" stroke-width="0.65">−</tspan>"#),
    );
    write!(
        svg,
        r#"<path d="M{cx} {cy}L469 413" stroke="{ink}" stroke-width="1.7"/>
<path d="M{ax} {ay}L662 445" stroke="{green_text}" stroke-width="1.7"/>
<path transform="translate({cx} {cy})" d="M0 -12L12 0L0 12L-12 0Z" fill="{ink}" stroke="white" stroke-width="2"/>
<path transform="translate({ax} {ay})" d="M0 -10L10 0L0 10L-10 0Z" fill="{green}" stroke="white" stroke-width="1.5"/>
<g text-anchor="start">
<text x="466" y="434">Center<tspan x="466" dy="23">f <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {}</tspan></text>
<text x="672" y="450" fill="{green_text}">Accepted<tspan x="672" dy="23">f <tspan stroke="{green_text}" stroke-width="0.65">=</tspan> {accepted}</tspan></text>
</g></g></svg>"#,
        wide.objective_value
    ).unwrap();
    SvgPlot {
        svg,
        plotted: 5,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
