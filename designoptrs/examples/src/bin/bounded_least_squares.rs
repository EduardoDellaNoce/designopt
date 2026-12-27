//! See why a limit on one coefficient changes the best value of another.
//!
//! Two measurements suggest that the coefficients sum to 5 and the first coefficient is 4.
//! Nonnegative least squares fits both measurements exactly. What if the first coefficient
//! cannot exceed 2? Clipping the first coefficient leaves both predictions too low.
//! The hollow square shows this comparison point. The bounded solver first reaches the
//! limit on the first coefficient. It then refits the second coefficient to restore the sum.
//!
//! The negative gradient `w = Aᵀ(b − Ax)` points toward the steepest decrease.
//! At the bounded fit, positive w1 calls for an increase that the upper bound blocks.
//! The free coefficient has zero slope. These signs certify a minimum for this convex cost.
//! See [`designopt_point::linear_least_squares`] for the sign test at each type of bound.
//!
//! Compare the first recorded step with the hollow square in `decision.svg`.
//! Run `cargo run -p designopt-examples --bin bounded_least_squares` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::linear_least_squares::{
    LinearLeastSquaresOptions, LinearLeastSquaresResult, bounded_least_squares,
};
use ndarray::{Array1, Axis, array};

/// Compare clipping with a bounded refit and check the gradient at the new minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Compare clipping with refitting after a new upper bound on the first coefficient.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let a = array![[1., 1.], [1., 0.]];
    let b = array![5., 4.];
    let options = LinearLeastSquaresOptions::default();
    // Substitution gives the exact fit before imposing the upper bound.
    let original = array![b[1], b[0] - b[1]];
    let bounded = bounded_least_squares(
        a.view(),
        b.view(),
        array![0., 0.].view(),
        array![2., f64::INFINITY].view(),
        &options,
        None,
    )?;
    explain_steps(&out, &a, &options, &original, &bounded)?;

    let residual = a.dot(&bounded.point) - &b;
    say!(
        out,
        "{} after {} free-set solves. Residuals {residual:.3}",
        bounded.status.as_str(),
        bounded.counts.subproblems
    );
    let path = recorded_path(
        bounded.initial_point.view(),
        Some(bounded.initial_objective_value),
        bounded
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(
        &out,
        "Bounded least squares",
        &path,
        bounded.model.bounds(),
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
    a: &ndarray::Array2<f64>,
    options: &LinearLeastSquaresOptions,
    original: &Array1<f64>,
    bounded: &LinearLeastSquaresResult,
) -> Result<()> {
    if !bounded.success {
        return Err(DesignOptError::Numerical(
            "The bounded fit failed its optimality check.".into(),
        ));
    }

    // Clip only for comparison. The bounded solver starts at zero.
    let clipped = bounded.model.bounds().clip(original.view())?;
    let clipped_cost = bounded
        .model
        .objective(clipped.view().insert_axis(Axis(0)))?[0];
    let w = a.t().dot(&(-&bounded.final_residuals));
    let first = bounded
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The first bounded step is missing.".into()))?;
    let close = |x: &Array1<f64>, expected: [f64; 2]| {
        (x[0] - expected[0]).abs() < 1e-12 && (x[1] - expected[1]).abs() < 1e-12
    };
    if !(close(original, [4., 1.])
        && first.blocking_variable == Some(0)
        && close(&first.point, [2., 0.])
        && bounded.history.len() == 2
        && bounded.history[1].entering_variable == Some(1)
        && close(&bounded.point, [2., 3.])
        && bounded.objective_value < clipped_cost
        && w[0] > 0.
        && w[1].abs() <= options.tolerance)
    {
        return Err(DesignOptError::Numerical(
            "The refit must lower the cost along the limit and leave the negative gradient pointing outward.".into(),
        ));
    }

    say!(
        out,
        "The nonnegative fit {:.2} has cost {:.2}.",
        original,
        0.0
    );
    say!(
        out,
        "Clipping alone gives {clipped:.2} with cost {clipped_cost:.2}."
    );
    say!(
        out,
        "The bounded solver reaches the limit at {:.2}.",
        first.point
    );
    say!(
        out,
        "Refitting gives {:.2} with cost {:.2}.",
        bounded.point,
        bounded.objective_value
    );
    say!(
        out,
        "The upper bound blocks an increase in x1 (w1 = {:+.2}).",
        w[0]
    );
    say!(
        out,
        "The free coefficient x2 has zero slope (w2 = {:.2}).",
        w[1]
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &fit_svg(original, bounded, &clipped, clipped_cost, &w),
        )?;
    }
    Ok(())
}

/// Draw the cost contours, bounded step and negative gradient on equal coordinate scales.
fn fit_svg(
    original: &Array1<f64>,
    bounded: &LinearLeastSquaresResult,
    clipped: &Array1<f64>,
    clipped_cost: f64,
    w: &Array1<f64>,
) -> SvgPlot {
    let scale = 132.;
    let x = |p: f64| 77. + scale * p;
    let y = |p: f64| 618. - scale * p;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let first = &bounded.history[0];
    let (fx, fy) = point(&first.point);
    let (ox, oy) = point(original);
    let (cx, cy) = point(clipped);
    let (bx, by) = point(&bounded.point);
    let (tx, ty) = point(&(&bounded.point + w));
    let shaft_end = tx - 10.0;
    let limit = bounded.model.bounds().upper()[0];
    let edge = x(limit);
    let width = edge - x(0.);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let blue_text = hex(darker_color(item_color(0), 0.78));
    let purple = hex(item_color(3));
    let purple_text = hex(darker_color(item_color(3), 0.78));
    let ink = "#12283d";
    let gray = "#526174";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="696" viewBox="0 0 900 696">
<title>How an upper bound changes a linear least squares fit</title>
<desc>The dashed line shows clipping for comparison. The blue arrow shows the bounded solver refitting the second coefficient. The negative gradient points out of the allowed region.</desc>
<rect width="900" height="696" fill="white"/>
<defs><clipPath id="plot"><rect x="77" y="90" width="792" height="528"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="32" font-size="26">Limiting x<tspan dy="5" font-size="18">1</tspan><tspan dy="-5"> moves the best x</tspan><tspan dy="5" font-size="18">2</tspan><tspan dy="-5"> from {:.0} to {:.0}</tspan></text>
<text x="450" y="65">Gray contours show the cost [(x<tspan dy="4" font-size="13">1</tspan><tspan dy="-4"> <tspan stroke="{ink}" stroke-width="0.65">+</tspan> x</tspan><tspan dy="4" font-size="13">2</tspan><tspan dy="-4"> <tspan stroke="{ink}" stroke-width="0.65">−</tspan> 5)</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7"> <tspan stroke="{ink}" stroke-width="0.65">+</tspan> (x</tspan><tspan dy="4" font-size="13">1</tspan><tspan dy="-4"> <tspan stroke="{ink}" stroke-width="0.65">−</tspan> 4)</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7">] / 2</tspan></text>
<rect x="77" y="90" width="{width}" height="528" fill="#eaf3fb"/>
<g clip-path="url(#plot)">
<g transform="matrix(1 1 0 1 {ox} {oy})" fill="none" stroke="#b5bfcc" stroke-width="1.25">"##,
        original[1], bounded.point[1]
    );
    // A residual circle maps to an ellipse about the exact fit.
    // For u = r2 and v = -r1 the screen offsets are (u, u + v), before scaling.
    for level in [0.1_f64, 0.5, 1., 2., 4., 6., 9., 13., 17.] {
        let radius = scale * (2. * level).sqrt();
        write!(svg, r#"<circle r="{radius}"/>"#).unwrap();
    }
    svg.push_str(r#"</g></g><g font-size="16">"#);
    for tick in 0..=6 {
        write!(svg, r#"<text x="{}" y="644">{tick}</text>"#, x(tick.into())).unwrap();
        if tick <= 4 {
            write!(
                svg,
                r#"<text x="59" y="{}">{tick}</text>"#,
                y(tick.into()) + 5.
            )
            .unwrap();
        }
    }
    write!(
        svg,
        r##"</g>
<text x="473" y="677">First coefficient x<tspan dy="4" font-size="13">1</tspan></text>
<text transform="translate(24 354) rotate(-90)">Second coefficient x<tspan dy="4" font-size="13">2</tspan></text>
<path d="M{edge} 90V618" stroke="#8094a6" stroke-width="6"/>
<path d="M{ox} {oy}L{cx} {cy}" stroke="{gray}" stroke-width="2.5" stroke-dasharray="9 6"/>
<path transform="translate({cx} {cy})" d="M11 0L28 -7V7Z" fill="{gray}"/>
<path d="M{fx} {fy}L{bx} {by}" stroke="{blue}" stroke-width="4"/>
<path transform="translate({bx} {by})" d="M0 10L-7 27H7Z" fill="{blue}"/>
<path d="M{bx} {by}L{shaft_end} {ty}" stroke="{purple}" stroke-width="4"/>
<path transform="translate({tx} {ty})" d="M0 0L-18 -7V7Z" fill="{purple}"/>
<circle cx="{fx}" cy="{fy}" r="8" fill="{ink}" stroke="white" stroke-width="2"/>
<circle cx="{ox}" cy="{oy}" r="8" fill="white" stroke="{ink}" stroke-width="3"/>
<rect x="-7" y="-7" width="14" height="14" transform="translate({cx} {cy})" fill="white" stroke="{gray}" stroke-width="3"/>
<path transform="translate({bx} {by})" d="M0 -11L11 0L0 11L-11 0Z" fill="{blue_text}" stroke="white" stroke-width="2"/>
<g stroke="white" stroke-width="5" stroke-linejoin="round" paint-order="stroke">
<text x="209" y="128" fill="{blue_text}">New limit on x<tspan dy="4" font-size="13">1</tspan><tspan dy="-4"> is {limit}</tspan></text>
<text x="209" y="360">Allowed region</text>
<text x="473" y="469" fill="{gray}">Clip x<tspan dy="4" font-size="13">1</tspan></text>
<text x="359" y="360" text-anchor="start" fill="{blue_text}">Refit x<tspan dy="4" font-size="13">2</tspan></text>
<text x="359" y="605" text-anchor="start">First bounded step, cost {:.2}</text>
<text x="473" y="202" fill="{purple_text}">Negative gradient w</text>
<g text-anchor="start" fill="{purple_text}">
<rect x="615" y="196" width="207" height="54" fill="white" stroke="none"/>
<text x="620" y="216">w<tspan dy="4" font-size="13">1</tspan><tspan dy="-4"> <tspan stroke="{purple_text}" stroke-width="0.65">=</tspan> <tspan stroke="{purple_text}" stroke-width="0.65">+</tspan>{:.0} points outward</tspan></text>
<text x="620" y="242">w<tspan dy="4" font-size="13">2</tspan><tspan dy="-4"> <tspan stroke="{purple_text}" stroke-width="0.65">=</tspan> {:.0} for free x</tspan><tspan dy="4" font-size="13">2</tspan></text>
</g>"##,
        first.objective_value, w[0], w[1]
    ).unwrap();
    for (p, label, cost, color, anchor, offset) in [
        (original, "Fit before the limit", 0.0, ink, "start", 19.),
        (
            clipped,
            "Clipping for comparison",
            clipped_cost,
            gray,
            "end",
            -19.,
        ),
        (
            &bounded.point,
            "Bounded fit",
            bounded.objective_value,
            &blue_text,
            "end",
            -19.,
        ),
    ] {
        let (px, py) = point(p);
        write!(
            svg,
            r#"<g transform="translate({} {py})" text-anchor="{anchor}" fill="{color}">
<text y="-6">{label}</text>
<text y="19">({:.0}, {:.0})   cost {cost:.2}</text></g>"#,
            px + offset,
            p[0],
            p[1]
        )
        .unwrap();
    }
    svg.push_str("</g></g></svg>");
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
