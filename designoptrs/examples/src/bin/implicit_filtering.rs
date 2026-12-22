//! See why implicit filtering halves the distance from the center to each sample.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin implicit_filtering`.
//! A plain run saves `Console Output.txt` and `implicit_filtering.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! On the unit interval, the stencil samples the objective a distance h to each
//! side of the center. The line through the two samples gives the central difference
//! slope. The wide stencil spans three full waves. Its samples have equal heights,
//! both above the center. This stencil failure makes the solver halve h.
//!
//! The narrow stencil gives a negative slope. Its right sample beats both line
//! search trials and becomes the new center. The gray curve shows the objective
//! between samples. Both stencils miss a deeper trough to the left. Even a failure
//! at the minimum scale cannot certify a global minimum.
//! See [`designopt_point::implicit_filtering`] for the step and stopping rules.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::implicit_filtering::{
    ImplicitFilteringIteration, ImplicitFilteringOptions, implicit_filtering,
};
use ndarray::{ArrayView1, array};

/// Superimpose a sine wave on a quadratic trend.
fn objective(x: f64) -> f64 {
    let offset = x - 0.5;
    offset.powi(2) + 0.04 * (10.0 * PI * offset).sin()
}

/// Solve the problem and check the first two stencils and the final stopping decision.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare two implicit filtering stencils on a rippled quadratic.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let options = ImplicitFilteringOptions {
        initial_scale: 0.3,
        retain_stencil: true,
        ..Default::default()
    };
    let result = implicit_filtering(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x[0])),
        array![0.5].view(),
        &PointBounds::new(array![0.0], array![1.0])?,
        None,
        &options,
        None,
    )?;
    let [wide, narrow, .., last] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(result.message));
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
    if out.folder().is_some() {
        out.write_svg("implicit_filtering.svg", &stencils_svg(wide, narrow))?;
    }
    out.finish()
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
