//! See why UOBYQA needs a sixth sample to determine mixed curvature.
//!
//! Unconstrained optimization by quadratic approximation (UOBYQA) fits a
//! quadratic to objective values. In two variables, the model has six terms.
//! The value at the origin fixes the constant. The values one unit either
//! side of the origin on each axis fix the linear and squared terms.
//! Here the two sides agree, so the linear terms vanish.
//!
//! The mixed curvature is the coefficient c of xy. It measures how the
//! slope in x changes with y. On either axis, xy vanishes. At (1, 1),
//! the product is one, so the error of the model with c = 0 gives the
//! missing coefficient. The view in decision.svg uses these samples.
//! The complete run starts at (-3, -3). Its first unit square gives the
//! same mixed curvature. The cost equals (x^2 + y^2 + (x - y)^2)/2,
//! so only (0, 0) attains zero.
//!
//! Set x = y = 1 in the two models in decision.svg. Which prediction matches the sixth sample?
//! Run `cargo run -p designopt-examples --bin uobyqa` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::TAU;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::uobyqa::{UobyqaOptions, uobyqa};
use designopt_point::workflow::PointProblem;
use ndarray::{Array2, ArrayView1, array};

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    p[0].powi(2) + p[1].powi(2) - p[0] * p[1]
}

/// Compare the mixed differences for two different unit squares.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("See how the sixth UOBYQA sample determines mixed curvature.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::unbounded(2)?,
        array![-3., -3.].view(),
    );
    let options = UobyqaOptions {
        retain_model: true,
        ..Default::default()
    };
    let result = uobyqa(&mut problem, &options, None)?;
    explain_steps(&out, &result)?;

    show_path(
        &out,
        "UOBYQA",
        &result.trajectory(),
        &problem.bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::interpolation::InterpolationResult<
        designopt_point::uobyqa::UobyqaIteration,
    >,
) -> Result<()> {
    let Some(first) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let hessian = first.model_hessian.as_ref().expect("retained Hessian");
    // Difference the two horizontal slopes on the unit square at the start.
    let start = &result.initial_point;
    let edge = |dy: f64| {
        objective(array![start[0] + 1., start[1] + dy].view())
            - objective(array![start[0], start[1] + dy].view())
    };
    let mixed = edge(1.) - edge(0.);
    let distance = result.point[0].hypot(result.point[1]);
    say!(
        out,
        "Mixed difference {mixed}. Recorded curvature {:.6}.",
        hessian[[0, 1]]
    );
    say!(
        out,
        "Final design {:.3e}. Distance to the origin {distance:.3e}.",
        result.point
    );
    if !(result.success && distance < 1e-7 && (hessian[[0, 1]] - mixed).abs() < 1e-10) {
        return Err(DesignOptError::Numerical(
            "Expected mixed curvature -1 and convergence at the origin.".into(),
        ));
    }
    // Translate the square to the origin to isolate the mixed term in the figure.
    let points = array![[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 1.]];
    let measured = objective(points.row(5));
    say!(
        out,
        "The five axis samples fit x^2 + y^2 + cxy for every c."
    );
    say!(
        out,
        "At (1, 1) the cost is {measured}. This gives c = {measured} - 2 = {mixed}."
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &contours_svg(&points, measured, hessian))?;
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

/// Compare the unit contours with and without the fitted mixed term.
fn contours_svg(points: &Array2<f64>, measured: f64, hessian: &Array2<f64>) -> SvgPlot {
    let ink = "#12283d";
    let blue = "#205d94";
    let purple = "#922965";
    let mixed = hessian[[0, 1]];
    let coefficient = format!("{mixed:.0}").replace('-', "−");
    let title = "Why UOBYQA needs six samples in two variables";
    let x = |p: f64| 319. + 164. * p;
    let y = |p: f64| 348. - 164. * p;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="610" viewBox="0 0 1100 610">
<title>{title}</title>
<desc>The dashed circle and the solid ellipse pass through the same four samples on the axes. Only the ellipse passes through the sixth sample, the diamond at (1, 1).</desc>
<rect width="1100" height="610" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="550" y="40" font-size="29">{title}</text>
<text x="319" y="95" font-size="22">Both model contours show <tspan font-style="italic">q</tspan>(<tspan font-style="italic">x, y</tspan>) = 1</text>
<path d="M73 348H565 M319 110V586" stroke="#93a6b8" stroke-width="1.7"/>
<path d="M319 184H483V348" fill="none" stroke="#6e8092" stroke-width="1.7" stroke-dasharray="2 3"/>
<g font-style="italic" font-size="22">
<text x="552" y="339">x</text>
<text x="335" y="129">y</text>
</g>
<g fill="#465a70" font-size="18">
<text x="134" y="333">−1</text>
<text x="504" y="375">1</text>
<text x="340" y="539">−1</text>
<text x="298" y="169">1</text>
<text x="300" y="377">0</text>
</g>"##
    );

    // Each ray meets q = 1 at radius 1/sqrt(q(u)) for its unit direction u.
    // The circle has 60 evenly spaced dashes with a gap at each axis marker.
    for (c, color, pattern) in [
        (
            0.0,
            blue,
            r#"stroke-dasharray="12 5.174" stroke-dashoffset="14.587""#,
        ),
        (mixed, purple, ""),
    ] {
        write!(
            svg,
            r#"<polyline fill="none" stroke="{color}" stroke-width="3.3" {pattern} points=""#
        )
        .unwrap();
        for i in 0..=400 {
            let (v, u) = (TAU * f64::from(i) / 400.).sin_cos();
            let diagonal = 0.5 * (hessian[[0, 0]] * u * u + hessian[[1, 1]] * v * v);
            let radius = 1.0 / (diagonal + c * u * v).sqrt();
            write!(svg, "{:.2},{:.2} ", x(radius * u), y(radius * v)).unwrap();
        }
        svg.push_str(r#""/>"#);
    }
    for point in points.rows().into_iter().take(5) {
        write!(
            svg,
            r#"<circle cx="{}" cy="{}" r="7" stroke="white" stroke-width="1.8"/>"#,
            x(point[0]),
            y(point[1])
        )
        .unwrap();
    }
    let (sx, sy) = (x(points[[5, 0]]), y(points[[5, 1]]));
    write!(
        svg,
        r#"<path transform="translate({sx} {sy})" d="M0 -12L12 0L0 12L-12 0Z" fill="{purple}" stroke="white" stroke-width="2"/>
<g font-size="22">
<text x="{sx}" y="147" fill="{purple}">Cost {measured}</text>
<text x="139" y="171" fill="{blue}"><tspan font-style="italic">c</tspan> = 0</text>
<path d="M150 181L203 232" stroke="{blue}" stroke-width="1.8"/>
<text x="375" y="396" fill="{purple}"><tspan font-style="italic">c</tspan> = {coefficient}</text>
<path d="M385 405L414 443" stroke="{purple}" stroke-width="1.8"/>
</g>
<g text-anchor="start">
<circle cx="614" cy="138" r="7"/>
<text x="644" y="146" font-size="24">Five samples on the axes</text>
<text x="644" y="186">The origin costs 0. The other four cost 1.</text>
<text x="644" y="224">Only the coefficient of <tspan font-style="italic">xy</tspan> remains unknown.</text>
<text x="644" y="277" font-size="24"><tspan font-style="italic">q</tspan>(<tspan font-style="italic">x, y</tspan>) = <tspan font-style="italic">x</tspan><tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> + </tspan><tspan font-style="italic">y</tspan><tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> + </tspan><tspan font-style="italic">cxy</tspan></text>
<text x="644" y="322">The coefficient <tspan font-style="italic">c</tspan> sets the mixed curvature.</text>
<text x="644" y="357">On either axis, <tspan font-style="italic">xy</tspan> = 0, so any <tspan font-style="italic">c</tspan> fits.</text>
<path transform="translate(614 419)" d="M0 -11L11 0L0 11L-11 0Z" fill="{purple}"/>
<text x="644" y="427" font-size="24" fill="{purple}">Sixth sample at (1, 1)</text>
<text x="644" y="471" fill="{blue}">With <tspan font-style="italic">c</tspan> = 0, the model predicts 2.</text>
<text x="644" y="509">The measured cost is {measured}.</text>
<g fill="{purple}" font-size="25">
<text x="644" y="564">2 + <tspan font-style="italic">c</tspan> = {measured}</text>
<path d="M775 555H804 M775 561H804 M797 549L806 558L797 567" stroke="{purple}" stroke-width="1.8" fill="none"/>
<text x="832" y="564"><tspan font-style="italic">c</tspan> = {coefficient}</text>
</g></g></g></svg>"#
    ).unwrap();
    SvgPlot {
        svg,
        plotted: points.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
