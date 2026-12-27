//! See how a quadratic constraint model corrects a step along a tangent.
//!
//! Constrained optimization by quadratic approximations (COBYQA) minimizes
//! `f = 2y - x` subject to `g = x² - 4y <= 0`. Five initial samples give
//! the slopes and curvature along the axes. Along x, the second difference
//! divided by the squared spacing is `(4 - 2(0) + 4) / 2² = 2`. Along y,
//! the slope is -4 and the curvature is zero. The first model sets the
//! unknown mixed derivative to zero. This reproduces g exactly here.
//!
//! At the origin, the linearized constraint requires y >= 0. The multiplier
//! in the Lagrangian `L = f + λg` balances the slopes in y. Solving
//! `2 - 4λ = 0` gives λ = 1/2. Along the tangent y = 0, the slope at the
//! origin is -1 and the curvature is `2λ = 1`. The model `-x + x²/2`
//! therefore has its minimum at x = 1, inside the trust radius of 2.
//!
//! Before testing a trial, the quadratic model predicts g = 1 at (1, 0).
//! The slope in y is -4. The second-order correction solves `1 - 4Δy = 0`.
//! The solver evaluates and accepts (1, 1/4) at cost -1/2.
//! Every feasible point satisfies `2y - x >= x²/2 - x = (x - 1)²/2 - 1/2`.
//! The accepted trial attains this lower bound.
//! See [`designopt_point::cobyqa`] for the method.
//!
//! Compare the tangent with the trial in decision.svg. Would the tangent alone satisfy the constraint?
//! Run `cargo run -p designopt-examples --bin cobyqa` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::cobyqa::{CobyqaDiagnostics, CobyqaOptions, cobyqa};
use designopt_point::constrained::{
    ConstrainedDiagnostics, ConstraintResiduals, NonlinearConstraints,
};
use ndarray::{ArrayView1, Axis, array};

fn residuals(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![constraint(p)], array![])
}

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    2. * p[1] - p[0]
}

/// Positive residuals identify samples below the parabola.
fn constraint(point: ArrayView1<'_, f64>) -> f64 {
    point[0].powi(2) - 4. * point[1]
}

/// Recover the tangent model and the correction from the first recorded step.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Inspect a COBYQA correction on a parabola.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let mut rows = residuals;
    let mut limits = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let bounds = PointBounds::new(array![-4., -4.], array![4., 4.])?;
    let options = CobyqaOptions {
        initial_radius: 2.,
        retain_model: true,
        ..Default::default()
    };
    let start = array![0., 0.];
    let result = cobyqa(
        &mut cost,
        start.view(),
        &bounds,
        &mut limits,
        &options,
        None,
    )?;
    explain_steps(&out, &result)?;

    show_constrained(
        &out,
        "COBYQA",
        &result,
        start.view(),
        &bounds,
        objective,
        residuals,
        &limits.tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let Some(first) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let Some(ConstrainedDiagnostics::Cobyqa(step)) = first.diagnostics.as_deref() else {
        return Err(DesignOptError::Numerical("Missing COBYQA decision.".into()));
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    if !(result.success
        && (result.point[0] - 1.).abs() < 1e-6
        && (result.point[1] - 0.25).abs() < 1e-6
        && result.objective_value.is_some_and(|f| near(f, -0.5)))
    {
        return Err(DesignOptError::Numerical(
            "The solve must reach the minimum at (1, 0.25).".into(),
        ));
    }

    let samples = step
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let gradients = step.model_gradients.as_ref().expect("retained gradients");
    let hessians = step.model_hessians.as_ref().expect("retained Hessians");
    let expected = [
        (0., 0., 0.),
        (2., 0., 4.),
        (-2., 0., 4.),
        (0., 2., -8.),
        (0., -2., 8.),
    ];
    if !(samples.dim() == (5, 2)
        && expected.iter().all(|&(x, y, g)| {
            samples
                .rows()
                .into_iter()
                .any(|p| near(p[0], x) && near(p[1], y) && near(constraint(p), g))
        })
        && step.model_center.iter().all(|&x| near(x, 0.))
        && gradients.dim() == (2, 2)
        && near(gradients[(0, 0)], -1.)
        && near(gradients[(0, 1)], 2.)
        && near(gradients[(1, 0)], 0.)
        && near(gradients[(1, 1)], -4.)
        && hessians.dim() == (2, 2, 2)
        && hessians
            .indexed_iter()
            .all(|(index, &value)| near(value, if index == (1, 0, 0) { 2. } else { 0. })))
    {
        return Err(DesignOptError::Numerical(
            "The first models must reproduce the cost and constraint.".into(),
        ));
    }

    // Balance the vertical slopes. Only the horizontal curvature enters the tangent model.
    let multiplier = -gradients[(0, 1)] / gradients[(1, 1)];
    let curvature = hessians[(0, 0, 0)] + multiplier * hessians[(1, 0, 0)];
    let distance = -gradients[(0, 0)] / curvature;
    let (Some(tangent), Some(trial)) = (&step.tangential_step, &step.trial_point) else {
        return Err(DesignOptError::Numerical(
            "The first step needs a tangent and an evaluated trial.".into(),
        ));
    };
    let constraint_hessian = hessians.index_axis(Axis(0), 1);
    let predicted =
        gradients.row(1).dot(tangent) + 0.5 * tangent.dot(&constraint_hessian.dot(tangent));
    let correction = -predicted / gradients[(1, 1)];
    if !(step
        .normal_step
        .as_ref()
        .is_some_and(|s| s.iter().all(|&v| near(v, 0.)))
        && near(distance, 1.)
        && distance <= step.trust_radius
        && near(tangent[0], distance)
        && near(tangent[1], 0.)
        && near(predicted, 1.)
        && near(correction, 0.25)
        && step.accepted
        && near(trial[0], distance)
        && near(trial[1], correction)
        && near(first.point[0], trial[0])
        && near(first.point[1], trial[1])
        && near(first.constraints.inequality[0], 0.)
        && near(first.objective_value, -0.5))
    {
        return Err(DesignOptError::Numerical(
            "The first correction must reach the minimum on the parabola.".into(),
        ));
    }

    say!(
        out,
        "The five samples give constraint curvature {:.0} along x.",
        hessians[(1, 0, 0)]
    );
    say!(
        out,
        "Balancing the y slopes gives a multiplier of {multiplier:.1}."
    );
    say!(
        out,
        "The tangent model has slope {:.0} and curvature {curvature:.0}.",
        gradients[(0, 0)]
    );
    say!(
        out,
        "Its minimum lies at x = {distance:.0} inside radius {:.0}.",
        step.trust_radius
    );
    say!(
        out,
        "The tangent reaches ({distance:.0}, 0). The model predicts g = {predicted:.0}."
    );
    say!(
        out,
        "The slope {:.0} in y gives a correction of {correction:.2}.",
        gradients[(1, 1)]
    );
    say!(
        out,
        "Accepted trial ({:.0}, {:.2}), cost {:.1}.",
        trial[0],
        trial[1],
        first.objective_value
    );
    say!(
        out,
        "Feasible minimum at ({:.0}, {:.2}), cost {:.1}.",
        result.point[0],
        result.point[1],
        result.objective_value.expect("checked cost")
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &step_svg(step, first.objective_value))?;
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

/// Compare all five samples with a closer view of the first corrected trial.
fn step_svg(step: &CobyqaDiagnostics, cost: f64) -> SvgPlot {
    let samples = step.interpolation_points.as_ref().expect("checked samples");
    let center = &step.model_center;
    let tangent = center + step.tangential_step.as_ref().expect("checked tangent");
    let trial = step.trial_point.as_ref().expect("checked trial");

    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let [r, g, b] = darker_color(BAD_COLOR, 0.75);
    let red = format!("#{r:02x}{g:02x}{b:02x}");
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let y = r#"<tspan font-style="italic">y</tspan>"#;
    let f = r#"<tspan font-style="italic">f</tspan>"#;
    let g = r#"<tspan font-style="italic">g</tspan>"#;
    let title = "COBYQA corrects the tangent step before testing it";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1440" height="996" viewBox="0 0 1440 996">
<title>{title}</title>
<desc>Five samples determine the curvature along x. The model predicts a violation of one at the tangent endpoint (1, 0). A vertical correction of 0.25 reaches the constrained minimum with cost −0.5.</desc>
<defs>
<path id="cross" d="M-11 -6L-6 -11L0 -5L6 -11L11 -6L5 0L11 6L6 11L0 5L-6 11L-11 6L-5 0Z" fill="{red}" stroke="white" stroke-width="2"/>
</defs>
<rect width="1440" height="996" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="23">
<text x="720" y="56" font-size="36">{title}</text>
<text x="720" y="124" fill="{gray}" font-size="26">Minimize {f} = 2{y} − {x} subject to {g} = {x}<tspan dy="-10" font-size="18">2</tspan><tspan dy="10"> − 4</tspan>{y} at most 0. Shading shows feasibility. Crosses mark violations.</text>
<text x="382" y="219" font-size="26">Five samples reveal the curvature</text>
<text x="1098" y="219" font-size="26">Closer view of the second-order correction</text>"##
    );

    // In each panel the tangents at a and b meet at ((a+b)/2, ab/4).
    // This control point gives an exact quadratic Bézier curve for y = x²/4.
    let overview = |u: f64, v: f64| (382. + 562. * u / 5.2, 488. - 498. * v / 5.2);
    let detail = |u: f64, v: f64| {
        (
            806. + 584. * (u + 0.3) / 1.9,
            239. + 498. * (1.1 - v) / 1.58,
        )
    };
    for (a, b, map) in [
        (-2.6, 2.6, &overview as &dyn Fn(f64, f64) -> (f64, f64)),
        (-0.3, 1.6, &detail),
    ] {
        let (left, ly) = map(a, a * a / 4.);
        let (right, ry) = map(b, b * b / 4.);
        let (cx, cy) = map((a + b) / 2., a * b / 4.);
        let curve = format!("M{left} {ly}Q{cx} {cy} {right} {ry}");
        write!(
            svg,
            r##"<path d="{curve}V239H{left}Z" fill="#e1f1eb"/>
<path d="{curve}" stroke="{ink}" stroke-width="3.3" fill="none"/>
<text x="{}" y="788">{x}</text>
<text transform="translate({} 488) rotate(-90)">{y}</text>"##,
            (left + right) / 2.,
            left - 62.
        )
        .unwrap();
    }
    for (tick, label) in [(-2., "−2"), (0., "0"), (2., "2")] {
        let (tx, ty) = overview(tick, tick);
        write!(svg,r#"<g fill="{gray}"><text x="{tx}" y="759">{label}</text><text x="95" y="{}" text-anchor="end">{label}</text></g>"#,ty+7.).unwrap();
    }
    for tick in [0., 0.5, 1., 1.5] {
        let (tx, _) = detail(tick, 0.);
        write!(
            svg,
            r#"<text x="{tx}" y="759" fill="{gray}">{tick:.1}</text>"#
        )
        .unwrap();
    }
    for tick in [0., 0.25, 0.5, 0.75, 1.] {
        let (_, ty) = detail(0., tick);
        write!(
            svg,
            r#"<text x="800" y="{}" fill="{gray}" text-anchor="end">{tick:.2}</text>"#,
            ty + 7.
        )
        .unwrap();
    }
    let (cx, cy) = overview(center[0], center[1]);
    for point in samples.rows() {
        let (px, py) = overview(point[0], point[1]);
        if (cx, cy) == (px, py) {
            continue;
        }
        write!(svg,r##"<path d="M{cx} {cy}L{px} {py}" stroke="#708196" stroke-width="2.5" stroke-dasharray="9 5"/>"##).unwrap();
    }
    for point in samples.rows() {
        let (px, py) = overview(point[0], point[1]);
        let value = constraint(point);
        let color = if value > 0. {
            write!(svg, r##"<use xlink:href="#cross" x="{px}" y="{py}"/>"##).unwrap();
            red.as_str()
        } else {
            write!(svg,r#"<circle cx="{px}" cy="{py}" r="11" fill="{blue}" stroke="white" stroke-width="2.5"/>"#).unwrap();
            blue
        };
        let (lx, anchor) = if point[0] == 0. {
            (px + 20., "start")
        } else {
            (px, "middle")
        };
        let ly = if point[1] == 0. { py + 39. } else { py + 6. };
        let label = format!("{value:.0}").replace('-', "−");
        write!(
            svg,
            r#"<text x="{lx}" y="{ly}" fill="{color}" text-anchor="{anchor}">{g} = {label}</text>"#
        )
        .unwrap();
    }
    write!(svg,r#"<text x="220" y="323">Boundary</text>
<text x="220" y="350">{y} = {x}<tspan dy="-9" font-size="16">2</tspan><tspan dy="9">/4</tspan></text>
<path d="M220 361V427" stroke="{ink}" stroke-width="1.6"/>"#).unwrap();

    let (sx, sy) = detail(center[0], center[1]);
    let (tx, ty) = detail(tangent[0], tangent[1]);
    let (ax, ay) = detail(trial[0], trial[1]);
    for (x0, y0, x1, y1, color) in [(sx, sy, tx, ty, blue), (tx, ty, ax, ay, green.as_str())] {
        let length = (x1 - x0).hypot(y1 - y0);
        let angle = (y1 - y0).atan2(x1 - x0).to_degrees();
        write!(svg,r#"<g transform="translate({x0} {y0}) rotate({angle})">
<path d="M10 0H{}" stroke="white" stroke-width="8"/>
<path d="M10 0H{}" stroke="{color}" stroke-width="5.5"/>
<path transform="translate({length} 0)" d="M-14 0L-31 -9V9Z" fill="{color}" stroke="{color}" stroke-linejoin="round" stroke-width="2"/>
</g>"#,length-29.,length-29.).unwrap();
    }
    let correction = trial[1] - tangent[1];
    let price = format!("{cost:.1}").replace('-', "−");
    write!(svg,r##"<circle cx="{sx}" cy="{sy}" r="11" fill="{blue}" stroke="white" stroke-width="2.5"/>
<use xlink:href="#cross" x="{tx}" y="{ty}"/>
<path transform="translate({ax} {ay})" d="M0 -15L15 0L0 15L-15 0Z" fill="{green}" stroke="white" stroke-width="2.5"/>
<g fill="{blue}">
<text x="1052" y="624">Tangent step</text>
<text x="{sx}" y="646">Start</text>
<text x="{sx}" y="670">(0, 0)</text>
</g>
<g fill="{red}">
<text x="{tx}" y="662">Before correction</text>
<text x="{tx}" y="687">(1, 0)</text>
</g>
<g fill="{green}">
<text x="1234" y="541" text-anchor="start">Add {correction:.2}</text>
<text x="1234" y="565" text-anchor="start">to {y}</text>
<text x="1083" y="375">Accepted minimum</text>
<text x="1083" y="405">(1, 0.25), cost {price}</text>
<path d="M1118 419L1195 496" stroke="{green}" stroke-width="1.6"/>
</g>
<g transform="translate(382 0)">
<text y="881">Along {x}, the curvature of {g} is (4 − 2(0) + 4)/2<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> = 2.</tspan></text>
<text y="911">A multiplier of 1/2 balances the slopes in {y}.</text>
<text y="942">On {y} = 0, {f} + {g}/2 = −{x} + {x}<tspan dy="-9" font-size="16">2</tspan><tspan dy="9">/2 is lowest at </tspan>{x} = 1.</text>
</g>
<g transform="translate(1098 0)">
<text y="881">At (1, 0) the model predicts {g} = 1.</text>
<text y="911">The slope in {y} is −4, so 1 − 4Δ{y} = 0.</text>
<text y="942">Raising {y} by 1/4 restores feasibility.</text>
</g>
</g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: samples.nrows() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
