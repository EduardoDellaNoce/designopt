//! See why a second constraint cuts the projected step in half.
//!
//! Minimize half the squared distance to (4, 3) with `x <= 2` and `y <= 1`.
//! At (0, 1) the negative gradient points outside the feasible region.
//! For this quadratic a unit step along it would reach the unconstrained minimum.
//! Projection onto the active face `y = 1` removes the vertical component.
//! The projected direction d is horizontal, but the constraint `x <= 2`
//! blocks the step halfway along d. Both constraints are active at the corner.
//! See [Rosen gradient projection](designopt_point::gradient_projection) for the stationarity checks.
//!
//! Compare the projected direction with the accepted step in `decision.svg`.
//! Run `cargo run -p designopt-examples --bin gradient_projection` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    NonlinearConstraints,
};
use designopt_point::gradient_projection::{
    GradientProjectionOptions, gradient_projection_with_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, array};

fn inequalities(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p[0] - 2., p[1] - 1.], array![])
}

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    ((p[0] - 4.).powi(2) + (p[1] - 3.).powi(2)) / 2.
}

/// Check the first projection, the step to the blocking face and stationarity at the corner.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow the projected direction to the first blocking constraint.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let target = array![4.0, 3.0];
    let limits = array![2.0, 1.0];
    let bounds = PointBounds::new(array![-1., -1.], array![5., 4.])?;
    let tolerances = ConstraintTolerances::uniform(2, 0, 1e-6)?;
    let mut residuals = inequalities;
    let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let start = array![0., 1.];
    let result = gradient_projection_with_callbacks(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        start.view(),
        &bounds,
        &mut constraints,
        &GradientProjectionOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |p: ArrayView1<'_, f64>| Ok(&p - &target)),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: Array2::eye(2),
                    equality: Array2::zeros((0, 2)),
                })
            }),
            ..Default::default()
        },
        None,
    )?;

    explain_steps(&out, &target, &limits, &result)?;

    let residual = inequalities(result.point.view())?;
    say!(
        out,
        "{} after {} objective evaluations. Inequality residuals {:.3e}",
        result.status.as_str(),
        result.counts.objective,
        residual.inequality
    );
    show_constrained(
        &out,
        "Gradient projection",
        &result,
        start.view(),
        &bounds,
        cost,
        inequalities,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    target: &Array1<f64>,
    limits: &Array1<f64>,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result.history.first().ok_or_else(|| {
        DesignOptError::Numerical(format!("No projected step. {}", result.message))
    })?;
    let model = first.linearization.as_ref().expect("retained derivatives");
    let step = first
        .gradient_projection
        .as_ref()
        .expect("projection record");
    let direction = step.direction.as_ref().expect("feasible start");
    let start = &model.point;
    let descent = -&model.objective_gradient;
    let normal = array![0., 1.];
    let tangent = &descent - descent.dot(&normal) * &normal;
    let fraction = (limits[0] - start[0]) / tangent[0];
    say!(
        out,
        "Predicted projection {tangent}. Fraction to the next face {fraction}."
    );
    let close = |v: Array1<f64>| v.iter().all(|d| d.abs() < 1e-12);
    if !(close(start + &descent - target)
        && close(direction - &tangent)
        && (step.step_length - fraction).abs() < 1e-12
        && close(&step.step - step.step_length * direction)
        && close(&first.point - limits)
        && close(&result.point - limits)
        && result.success
        && result
            .stationarity_evidence
            .as_ref()
            .is_some_and(|e| e.stationary))
    {
        return Err(DesignOptError::Numerical(format!(
            "Expected a stationary corner halfway along the projection. {}",
            result.message
        )));
    }

    say!(
        out,
        "At {} on y = 1, the negative gradient {} points outside.",
        coordinates(start),
        coordinates(&descent)
    );
    say!(
        out,
        "Projection onto this face gives direction d = {}.",
        coordinates(direction)
    );
    say!(
        out,
        "The constraint x <= 2 allows {:.0}% of d.",
        100.0 * step.step_length
    );
    say!(
        out,
        "The accepted step {} reaches {} with f = {:.0}.",
        coordinates(&step.step),
        coordinates(&first.point),
        first.objective_value
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &projection_svg(start, &descent, direction, &first.point),
        )?;
    }
    Ok(())
}

/// Display the checked integer coordinates without signed zeros from projection roundoff.
fn coordinates(p: &Array1<f64>) -> String {
    format!("({}, {})", p[0].round() as i32, p[1].round() as i32)
}

/// Draw the two unit-step constructions and the accepted design on equal coordinate scales.
fn projection_svg(
    start: &Array1<f64>,
    descent: &Array1<f64>,
    direction: &Array1<f64>,
    corner: &Array1<f64>,
) -> SvgPlot {
    let scale = 121.0;
    let x = |v: f64| 176.0 + scale * v;
    let y = |v: f64| 482.0 - scale * v;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let (sx, sy) = point(start);
    let (tx, ty) = point(&(start + descent));
    let (px, py) = point(&(start + direction));
    let (cx, cy) = point(corner);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let ink = "#12283d";
    let purple = hex(darker_color(item_color(3), 0.83));
    let blue = hex(item_color(0));
    let blue_text = hex(darker_color(item_color(0), 0.8));
    let green = hex(GOOD_COLOR);
    let green_text = hex(darker_color(GOOD_COLOR, 0.73));
    let title = "A second constraint cuts the projected step in half";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="820" height="610" viewBox="0 0 820 610">
<title>{title}</title>
<desc>Projection removes the vertical component of the negative gradient. The green arrow ends at the constrained minimum. The dashed segment extends to the full projection.</desc>
<rect width="820" height="610" fill="white"/>
<defs><clipPath id="plot"><rect x="70" y="82" width="730" height="460"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="410" y="34" font-size="25">{title}</text>
<text x="410" y="64" fill="#354861">Gray contours show f(x, y) = ((x <tspan stroke="#354861" stroke-width="0.65">−</tspan> 4)<tspan dy="-7" font-size="13">2</tspan><tspan dy="7"> + (y <tspan stroke="#354861" stroke-width="0.65">−</tspan> 3)</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7">) / 2</tspan></text>
<g clip-path="url(#plot)">
<path d="M70 {sy}H{cx}V542H70Z" fill="#ecf7ef"/>
<g fill="none" stroke="#c3cdd5" stroke-width="1.25">"##
    );
    // The exact contour f = level is a circle of radius sqrt(2 level).
    for level in [0.5_f64, 2.0, 4.0, 7.0, 10.0, 14.0] {
        let radius = scale * (2.0 * level).sqrt();
        write!(svg, r#"<circle cx="{tx}" cy="{ty}" r="{radius}"/>"#).unwrap();
    }
    write!(
        svg,
        r##"</g>
<path d="M70 {sy}H{cx}V542" stroke="{ink}" stroke-width="2.5" fill="none"/>
<path d="M{tx} {ty}L{px} {py}" stroke="{ink}" stroke-width="2" stroke-dasharray="3 5"/>
<path d="M{px} {py}h-35v-35h35" stroke="{ink}" stroke-width="1.5" fill="none"/>
</g>
<g font-size="16">"##
    )
    .unwrap();
    for tick in 0..=5 {
        write!(svg, r#"<text x="{}" y="565">{tick}</text>"#, x(tick as f64)).unwrap();
        if tick <= 3 {
            write!(
                svg,
                r#"<text x="53" y="{}">{tick}</text>"#,
                y(tick as f64) + 5.0
            )
            .unwrap();
        }
    }
    svg.push_str(r#"</g><text x="435" y="592">x</text><text x="25" y="318">y</text>"#);

    for ((a, b), (u, v), color, dash) in [
        ((sx, sy), (tx, ty), &purple, "none"),
        ((cx, cy), (px, py), &blue, "10 6"),
        ((sx, sy), (cx, cy), &green, "none"),
    ] {
        let angle = (v - b).atan2(u - a).to_degrees();
        write!(
            svg,
            r#"<path d="M{a} {b}L{u} {v}" stroke="{color}" stroke-width="4" stroke-dasharray="{dash}"/>
<path transform="translate({u} {v}) rotate({angle})" d="M-9 0L-25 -7V7Z" fill="{color}"/>"#
        ).unwrap();
    }
    let angle = (ty - sy).atan2(tx - sx).to_degrees();
    write!(
        svg,
        r##"<circle cx="{sx}" cy="{sy}" r="8" fill="{ink}" stroke="white" stroke-width="2"/>
<path transform="translate({tx} {ty})" d="M-7 -7L7 7M-7 7L7 -7" stroke="{purple}" stroke-width="5"/>
<circle cx="{px}" cy="{py}" r="8" fill="white" stroke="{blue}" stroke-width="3"/>
<path transform="translate({cx} {cy})" d="M0 -11L11 0L0 11L-11 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<rect x="68" y="284" width="145" height="48" fill="white"/>
<rect x="675" y="185" width="103" height="70" fill="white"/>
<rect x="128" y="449" width="212" height="49" fill="#ecf7ef"/>
<g stroke="white" stroke-width="5" stroke-linejoin="round" paint-order="stroke">
<text x="{tx}" y="97" fill="{purple}">Unconstrained minimum</text>
<text transform="translate(408 220) rotate({angle})" fill="{purple}">Negative gradient {}</text>
<text x="727" y="202">Removed<tspan x="727" dy="23">component</tspan><tspan x="727" dy="23">{}</tspan></text>
<text x="139" y="301">Start on the<tspan x="139" dy="24">active face y = 1</tspan></text>
<text x="{cx}" y="331" fill="{green_text}">Constrained minimum</text>
<text x="567" y="331" fill="{blue_text}">Unused half</text>
<text x="{px}" y="405" fill="{blue_text}">Full projection d = {}</text>
<text x="434" y="490" text-anchor="start">Blocking face x = 2</text>
</g>
<g stroke="#ecf7ef" stroke-width="5" stroke-linejoin="round" paint-order="stroke">
<text x="297" y="399" fill="{green_text}">Accepted step 0.5 d</text>
<text x="234" y="466">Feasible designs<tspan x="234" dy="26">x at most 2, y at most 1</tspan></text>
</g></g></svg>"##,
        coordinates(descent), coordinates(&(descent - direction)), coordinates(direction)
    ).unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
