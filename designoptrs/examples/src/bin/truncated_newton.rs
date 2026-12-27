//! See why truncated Newton stops the inner solve at negative curvature.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin truncated_newton`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! The objective `f(x, y) = x² − y²` has minima at (0, ±2) on the box [−2, 2]².
//! An exact Newton step solves for a zero gradient and reaches the saddle at (0, 0).
//!
//! The figure follows the first outer step from (1, 0.5). The inner conjugate
//! gradient (CG) solve first minimizes the quadratic along the negative gradient.
//! The next CG direction p has negative curvature, `pᵀ H p < 0`, where H is the Hessian.
//! The dashed arrow shows this direction at a shorter length. The dotted extension
//! reaches the saddle, a maximum along this line. CG keeps its first step.
//! The Armijo line search accepts that step in full.
//!
//! Inspect `result.history[1]` to see what changes when the first CG direction
//! has negative curvature. See [`designopt_point::truncated_newton`] for the stopping rules.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions,
    gradient_views::{show_path, show_search},
    say,
};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::truncated_newton::{
    TruncatedNewtonInnerExit, TruncatedNewtonIteration, truncated_newton,
};
use ndarray::{Array1, ArrayView1, array};

/// Evaluate the saddle function in design coordinates.
fn objective(point: ArrayView1<'_, f64>) -> f64 {
    point[0].powi(2) - point[1].powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow the first truncated Newton step near a saddle.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    // This quadratic has the same Hessian everywhere. Save the first two actual
    // directions and curvatures before the inner solver discards them.
    let diagonal = array![2.0, -2.0];
    let mut probes = Vec::new();
    let mut product = |_: ArrayView1<'_, f64>, p: ArrayView1<'_, f64>| {
        let image = &p * &diagonal;
        if probes.len() < 2 {
            probes.push((p.to_owned(), p.dot(&image)));
        }
        Ok(image)
    };
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let result = truncated_newton(
        &mut |point: ArrayView1<'_, f64>| Ok(objective(point)),
        array![1.0, 0.5].view(),
        &bounds,
        &Default::default(),
        Some(&mut |point: ArrayView1<'_, f64>| Ok(&point * &diagonal)),
        Some(&mut product),
        None,
        None,
    )?;

    explain_steps(&out, &diagonal, &probes, &result)?;

    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| {
            step.search_direction
                .as_ref()
                .expect("retained direction")
                .view()
        })
        .collect();
    show_path(
        &out,
        "Truncated Newton",
        &result.trajectory(),
        &bounds,
        objective,
        &directions,
    )?;
    let first = &result.history[0];
    let search = first.line_search.as_ref().expect("retained line search");
    show_search(
        &out,
        "",
        first.iteration,
        &search.clone().into(),
        first.step_size,
        first.objective_value,
        |t| objective((&first.starting_point + t * &directions[0]).view()),
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    diagonal: &Array1<f64>,
    probes: &[(Array1<f64>, f64)],
    result: &designopt_point::truncated_newton::TruncatedNewtonResult,
) -> Result<()> {
    let ([first, second, ..], [(p1, c1), (p2, c2)]) = (result.history.as_slice(), probes) else {
        return Err(DesignOptError::Numerical(format!(
            "Expected two CG passes and two outer steps. {}",
            result.message
        )));
    };
    let start_value = result.initial_objective_value.expect("evaluated start");
    let g = first.gradient.as_ref().expect("retained gradient");
    // On the first ray, f(x + t p) = f(x) + t gᵀp + t² pᵀHp / 2.
    let ray_minimum = &first.starting_point - p1 * (g.dot(p1) / c1);
    let newton = &first.starting_point - g / diagonal;
    let on_second_line = &first.point + p2 * ((newton[0] - first.point[0]) / p2[0]);
    if !(first.inner_exit == TruncatedNewtonInnerExit::NegativeCurvature
        && first.inner_iterations == 2
        && first.hessian_vector_products == 2
        && !first.descent_fallback
        && first.step_size == 1.0
        && first
            .line_search
            .as_ref()
            .is_some_and(|search| search.converged)
        && first.objective_value < start_value
        && *c1 > 0.0
        && *c2 < 0.0
        && p1 == -g
        && (&ray_minimum - &first.point)
            .iter()
            .all(|d| d.abs() < 1e-12)
        && (&on_second_line - &newton).iter().all(|d| d.abs() < 1e-12))
    {
        return Err(DesignOptError::Numerical(
            "Expected a full step to the first ray minimum and negative curvature on the line through the saddle.".into(),
        ));
    }
    if !(second.inner_exit == TruncatedNewtonInnerExit::NegativeCurvature
        && second.inner_iterations == 1
        && second.descent_fallback
        && result.success
        && result.point[0].abs() < 1e-12
        && result.point[1] == 2.0)
    {
        return Err(DesignOptError::Numerical(
            "Expected a gradient fallback on the second outer step and a minimum at (0, 2).".into(),
        ));
    }

    say!(
        out,
        "The first two CG directions have curvatures {c1:.3} and {c2:.3}."
    );
    say!(
        out,
        "The exact Newton step would end at the saddle {newton:.2}."
    );
    say!(
        out,
        "Armijo accepts the full first CG step to {:.3}. The objective falls from {start_value:.3} to {:.3}.",
        first.point,
        first.objective_value
    );
    say!(
        out,
        "On the next solve, negative curvature on the first pass triggers the gradient fallback."
    );
    say!(
        out,
        "The solver reaches {:.3} in {} outer steps.",
        result.point,
        result.n_iterations
    );
    out.write_svg("truncated_newton.svg", &step_svg(first, &newton, p2, *c2))?;
    say!(
        out,
        "Final cost {:.5e}   minimum -4 at (0, ±2)",
        objective(result.point.view())
    );
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    Ok(())
}

/// Draw the objective contours and exact Newton point behind the measured first step.
fn step_svg(
    first: &TruncatedNewtonIteration,
    newton: &Array1<f64>,
    p: &Array1<f64>,
    curvature: f64,
) -> SvgPlot {
    let x = |v: f64| 465.0 + 240.0 * v;
    let y = |v: f64| 552.0 - 240.0 * v;
    let position = |v: &Array1<f64>| (x(v[0]), y(v[1]));
    let (sx, sy) = position(&first.starting_point);
    let (ax, ay) = position(&first.point);
    let (nx, ny) = position(newton);
    let tip = &first.point + p * (0.52 / p[0].hypot(p[1]));
    let (tx, ty) = position(&tip);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.78));
    let purple = hex(darker_color(item_color(3), 0.85));
    let green = hex(darker_color(GOOD_COLOR, 0.76));
    let ink = "#12283d";
    let title = "Negative curvature stops the Newton solve early";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="720" viewBox="0 0 900 720">
<title>{title}</title>
<desc>The solid arrow ends at the accepted point. The dashed arrow shows the next direction tested by conjugate gradients. The dotted extension meets the exact Newton step at the saddle.</desc>
<rect width="900" height="720" fill="white"/>
<defs><clipPath id="plot"><rect x="81" y="96" width="768" height="552"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="450" y="35" font-size="28">{title}</text>
<text x="450" y="68" fill="#354861">For f(x, y) <tspan stroke="#354861" stroke-width="0.65">=</tspan> x<tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> </tspan><tspan stroke="#354861" stroke-width="0.65">−</tspan><tspan> y</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7">, the line search accepts the first conjugate gradient step in full.</tspan></text>
<g clip-path="url(#plot)" fill="none" stroke="#98aabd" stroke-width="1.5">"##
    );
    // Positive levels open along x and negative levels along y. The zero level
    // consists of the two straight lines y = ±x.
    for level in [-3.0_f64, -2.0, -1.0, 0.0, 1.0, 2.0] {
        for sign in [-1.0, 1.0] {
            svg.push_str(r#"<path d=""#);
            for i in -200..=200 {
                let t = f64::from(i) / 100.0;
                let other = sign * (t * t + level.abs()).sqrt();
                let (u, v) = if level > 0.0 { (other, t) } else { (t, other) };
                let command = if i == -200 { 'M' } else { 'L' };
                write!(svg, "{command}{:.2} {:.2}", x(u), y(v)).unwrap();
            }
            svg.push_str("\"/>\n");
        }
    }
    svg.push_str(r##"</g><g font-size="17" fill="#354861">"##);
    for i in -3..=3 {
        let tick = f64::from(i) / 2.0;
        let label = tick.to_string().replace(
            '-',
            r##"<tspan stroke="#354861" stroke-width="0.65">−</tspan>"##,
        );
        write!(svg, r#"<text x="{}" y="674">{label}</text>"#, x(tick)).unwrap();
        if tick >= 0.0 {
            write!(
                svg,
                r#"<text x="65" y="{}" text-anchor="end">{label}</text>"#,
                y(tick) + 6.0
            )
            .unwrap();
        }
    }
    let halo =
        r#"stroke="white" stroke-width="6" stroke-linejoin="round" paint-order="stroke fill""#;
    write!(
        svg,
        r##"</g><text x="465" y="704">x</text><text x="26" y="378">y</text>
<g fill="#4a5a70" font-size="17" {halo}>"##
    )
    .unwrap();
    for (level, u) in [
        (2.0_f64, 1.47_f64),
        (1.0, 1.45),
        (0.0, 1.42),
        (-1.0, 1.31),
        (-2.0, 1.04),
        (-3.0, 0.55),
    ] {
        let v = (u * u - level).sqrt();
        let label = level.to_string().replace(
            '-',
            r##"<tspan stroke="#4a5a70" stroke-width="0.65">−</tspan>"##,
        );
        write!(
            svg,
            r#"<g transform="translate({} {})"><rect x="-15" y="-10" width="30" height="20" fill="white" stroke="none"/><text y="6">{label}</text></g>"#,
            x(u),
            y(v)
        )
        .unwrap();
    }
    let step_angle = (sy - ay).atan2(sx - ax).to_degrees();
    let probe_shaft = (ty - ay).hypot(tx - ax) - 10.0;
    let probe_angle = (ty - ay).atan2(tx - ax).to_degrees();
    let start_value = objective(first.starting_point.view());
    let end_value = format!("{:.2}", first.objective_value).replace(
        '-',
        &format!(r#"<tspan stroke="{green}" stroke-width="0.65">−</tspan>"#),
    );
    let saddle_value = objective(newton.view());
    let curvature = format!("{curvature:.2}").replace(
        '-',
        &format!(r#"<tspan stroke="{purple}" stroke-width="0.65">−</tspan>"#),
    );
    let newton_angle = (sy - ny).atan2(sx - nx).to_degrees();
    let (mx, my) = ((sx + ax) / 2.0, (sy + ay) / 2.0);
    write!(svg,r##"</g>
<path d="M{sx} {sy}L{nx} {ny}" stroke="#53677d" stroke-width="2.3" stroke-dasharray="11 4 2 4"/>
<path transform="translate({nx} {ny}) rotate({newton_angle})" d="M14 0L29 -5V5Z" fill="#53677d"/>
<path d="M{nx} {ny}L{ax} {ay}" stroke="{purple}" stroke-width="3" stroke-linecap="round" stroke-dasharray="1 8"/>
<path transform="translate({ax} {ay}) rotate({probe_angle})" d="M15 0H{probe_shaft}" stroke="{purple}" stroke-width="3.5" stroke-dasharray="10 6"/>
<path transform="translate({tx} {ty}) rotate({probe_angle})" d="M0 0L-18 -7V7Z" fill="{purple}"/>
<path d="M{sx} {sy}L{ax} {ay}" stroke="{blue}" stroke-width="4"/>
<path transform="translate({ax} {ay}) rotate({step_angle})" d="M12 0L32 -8V8Z" fill="{blue}"/>
<circle cx="{sx}" cy="{sy}" r="8" fill="{ink}" stroke="white" stroke-width="2"/>
<path transform="translate({ax} {ay})" d="M0 -11L11 0L0 11L-11 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<path transform="translate({nx} {ny})" d="M-8 -8L8 8M-8 8L8 -8" stroke="{ink}" stroke-width="5"/>
<path d="M335 389H383" stroke="{purple}" stroke-width="1.6"/>
<g fill="white">
<rect x="299" y="142" width="313" height="49"/>
<rect x="718" y="414" width="94" height="56"/>
<rect x="188" y="205" width="98" height="54"/>
<rect x="496" y="546" width="177" height="26"/>
<rect x="496" y="571" width="167" height="26"/>
<rect x="496" y="596" width="81" height="24"/>
<rect x="96" y="365" width="233" height="28"/>
<rect x="200" y="391" width="129" height="24"/>
</g>
<g {halo}>
<text transform="translate({mx} {my}) rotate({step_angle})" y="-15" fill="{blue}">First step</text>
<text x="303" y="158" fill="{purple}" text-anchor="start">Second direction (arrow shortened)<tspan x="303" dy="26">Full direction curvature <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {curvature}</tspan></text>
<text x="326" y="383" fill="{purple}" text-anchor="end">The saddle is a maximum<tspan x="326" dy="26">along this line</tspan></text>
<text transform="translate({sx} {sy})" x="18" y="1" text-anchor="start">Start<tspan x="18" dy="26">f <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {start_value:.2}</tspan></text>
<text transform="translate({ax} {ay})" x="-23" y="-5" text-anchor="end" fill="{green}">Accepted<tspan x="-23" dy="26">f <tspan stroke="{green}" stroke-width="0.65">=</tspan> {end_value}</tspan></text>
<text transform="translate({nx} {ny})" x="35" y="12" text-anchor="start">Exact Newton step<tspan x="35" dy="25">ends at the saddle</tspan><tspan x="35" dy="25">f <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {saddle_value:.2}</tspan></text>
</g></g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
