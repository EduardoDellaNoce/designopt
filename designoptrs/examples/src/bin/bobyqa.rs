//! See how BOBYQA continues along a bound within one trust-region step.
//!
//! Bound optimization by quadratic approximation (BOBYQA) fits a model
//! to objective values. Here six samples determine the full quadratic
//! `q(x, y) = (x - 2)^2 + (x + y - 2)^2`. It matches the cost exactly.
//!
//! The view in decision.svg enlarges the first step from the best sample at (1, 1).
//! The model gradient there is (-2, 0), so the first direction increases x.
//! The line minimum at x = 1.5 lies beyond the upper bound of 1.4.
//! The box trust-region solver (TRSBOX) fixes x at 1.4 and restarts in y.
//! Both moves fit inside the trust region. The solver evaluates the cost
//! only at the endpoint of this step. The intermediate contact in the figure
//! comes from the recorded model. See [`designopt_point::bobyqa`].
//!
//! Inspect the six samples. Which sample reveals that moving in x also changes the slope in y?
//! Run `cargo run -p designopt-examples --bin bobyqa` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::bobyqa::{BobyqaIteration, BobyqaOptions, bobyqa};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use ndarray::{ArrayView1, array};

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    (p[0] - 2.0).powi(2) + (p[0] + p[1] - 2.0).powi(2)
}

/// Check the first model and the improvement along the bound.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Follow a BOBYQA step along a box face.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let bounds = PointBounds::new(array![-2.0, -2.0], array![1.4, 2.0])?;
    let bound = bounds.upper()[0];
    let mut problem = PointProblem::new(&mut cost, bounds, array![0.0, 0.0].view());
    let options = BobyqaOptions {
        n_interpolation_points: Some(6),
        retain_model: true,
        ..Default::default()
    };
    let result = bobyqa(&mut problem, &options, None)?;
    explain_steps(&out, bound, &result)?;

    show_path(
        &out,
        "BOBYQA",
        &result.trajectory(),
        &problem.bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bound: f64,
    result: &designopt_point::interpolation::InterpolationResult<BobyqaIteration>,
) -> Result<()> {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    if !(result.success && near(result.point[0], bound) && near(result.point[1], 0.6)) {
        return Err(DesignOptError::Numerical(
            "The solve must reach the bounded minimum at (1.4, 0.6).".into(),
        ));
    }
    let Some(first) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let (Some(trial), Some(observed)) = (&first.trial_point, first.trial_objective_value) else {
        return Err(DesignOptError::Numerical(
            "The first step must evaluate a trial.".into(),
        ));
    };
    let center = &first.model_center;
    let gradient = first.model_gradient.as_ref().expect("retained gradient");
    let hessian = first.model_hessian.as_ref().expect("retained Hessian");
    let values = first.interpolation_values.as_ref().expect("retained costs");
    let initial = values.iter().copied().fold(f64::INFINITY, f64::min);

    // The negative gradient points right. At the bound only x has changed.
    let line_minimum = 2. - center[1] / 2.;
    let face_minimum = 2. - bound;
    say!(
        out,
        "Samples {}",
        first
            .interpolation_points
            .as_ref()
            .expect("retained samples")
    );
    say!(
        out,
        "Line minimum at x = {line_minimum}. On the face, best y = {face_minimum:.1}."
    );
    let dx = bound - center[0];
    let predicted = initial + dx * (gradient[0] + 0.5 * dx * hessian[[0, 0]]);
    let distance = (trial[0] - center[0]).hypot(trial[1] - center[1]);
    if !(first.step_kind == "trust-region"
        && values.len() == 6
        && first.counts.objective == values.len() + 1
        && near(center[0], 1.0)
        && near(center[1], 1.0)
        && near(initial, 1.0)
        && near(gradient[0], -2.0)
        && near(gradient[1], 0.0)
        && near(hessian[[0, 0]], 4.0)
        && near(hessian[[0, 1]], 2.0)
        && near(hessian[[1, 0]], 2.0)
        && near(hessian[[1, 1]], 2.0)
        && near(trial[0], bound)
        && near(trial[1], face_minimum)
        && distance < first.trust_radius
        && near(predicted, 0.52)
        && near(observed, 0.36))
    {
        return Err(DesignOptError::Numerical(
            "The first trial must reduce cost along the upper bound of x.".into(),
        ));
    }
    say!(
        out,
        "First model center ({:.0}, {:.0}), gradient ({:.0}, {:.0}).",
        center[0],
        center[1],
        gradient[0],
        gradient[1]
    );
    say!(
        out,
        "Contact at ({bound:.1}, {:.0}), predicted cost {predicted:.2}.",
        center[1]
    );
    say!(
        out,
        "Trial at ({:.1}, {:.1}), observed cost {observed:.2}.",
        trial[0],
        trial[1]
    );
    say!(
        out,
        "Bounded minimum at ({:.1}, {:.1}), cost {:.2}.",
        result.point[0],
        result.point[1],
        result.objective_value.expect("observed minimum")
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &trial_svg(first, initial, predicted))?;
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

/// Show the two model moves and the single new observation on equal coordinate scales.
fn trial_svg(first: &BobyqaIteration, initial: f64, predicted: f64) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465a70";
    let blue = "#205d94";
    let purple = "#922965";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "BOBYQA keeps searching along the bound";
    let trial = first.trial_point.as_ref().expect("observed trial");
    let observed = first.trial_objective_value.expect("observed cost");
    let (x0, y0) = (first.model_center[0], first.model_center[1]);
    let (bound, y) = (trial[0], trial[1]);
    let horizontal = |x: f64| 208.0 + 480.0 * (x - 0.5);
    let vertical = |y: f64| 634.0 - 480.0 * (y - 0.31);
    let (cx, cy) = (horizontal(x0), vertical(y0));
    let (bx, ty) = (horizontal(bound), vertical(y));

    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="855" viewBox="0 0 1160 855">
<title>{title}</title>
<desc>The first model step moves from ({x0:.0}, {y0:.0}) to the bound at x = {bound:.1}. Holding x fixed and lowering y to {y:.1} reduces the model cost from {predicted:.2} to {observed:.2}. Only the endpoint needs a new evaluation.</desc>
<defs><clipPath id="window"><rect x="208" y="154" width="432" height="480"/></clipPath></defs>
<rect width="1160" height="855" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="580" y="48" font-size="32">{title}</text>
<text x="580" y="104" fill="{gray}">Curves show the model <tspan font-style="italic">q</tspan> = (<tspan font-style="italic">x</tspan> − 2)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + (</tspan><tspan font-style="italic">x</tspan> + <tspan font-style="italic">y</tspan> − 2)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8">, which equals the cost here.</tspan></text>
<text x="424" y="697" font-style="italic" font-size="24">x</text>
<text x="136" y="400" font-style="italic" font-size="24">y</text>
<g fill="{gray}">"##
    );
    for tick in [0.6, 0.8, 1.0, 1.2, 1.4] {
        write!(
            svg,
            r#"<text x="{}" y="661">{tick:.1}</text>"#,
            horizontal(tick)
        )
        .unwrap();
    }
    for tick in [0.4, 0.6, 0.8, 1.0, 1.2] {
        write!(
            svg,
            r#"<text x="194" y="{}" text-anchor="end">{tick:.1}</text>"#,
            vertical(tick) + 6.0
        )
        .unwrap();
    }
    // On q = level, the pair (x - 2, x + y - 2) lies on a circle.
    // Only the half with x below 2 can intersect the visible box.
    for level in [0.48_f64, 0.75, 1.0, 1.5, 2.0] {
        let radius = level.sqrt();
        let mut curve = String::new();
        for i in 0..=360 {
            let angle = PI * (f64::from(i) / 360.0 - 0.5);
            let (sine, cosine) = angle.sin_cos();
            let x = 2.0 - radius * cosine;
            let y = radius * (cosine + sine);
            write!(curve, "{:.2},{:.2} ", horizontal(x), vertical(y)).unwrap();
        }
        // Label the left solution of q(x, 0.45) = level on each curve.
        let label_y = 0.45_f64;
        let label_x = 2.0 - 0.5 * (label_y + (2.0 * level - label_y.powi(2)).sqrt());
        write!(svg,r##"<polyline points="{curve}" clip-path="url(#window)" fill="none" stroke="#708196" stroke-width="2"/>
<g transform="translate({:.2} {:.2})">
<rect x="-22" y="-13" width="44" height="26" fill="white"/>
<text y="6" font-size="20">{level}</text>
</g>"##,horizontal(label_x),vertical(label_y)).unwrap();
    }
    write!(svg,r##"</g>
<rect x="{bx}" y="154" width="360" height="480" fill="#f0f3f7"/>
<path d="M{bx} 154V{cy}M{bx} {ty}V634" stroke="{ink}" stroke-width="3" stroke-dasharray="14 11"/>
<path d="M{cx} {cy}H{}" stroke="{purple}" stroke-width="5"/>
<path transform="translate({bx} {cy})" d="M-16 0L-35 -9V9Z" fill="{purple}"/>
<path d="M{bx} {cy}V{}" stroke="{green}" stroke-width="5"/>
<path transform="translate({bx} {ty})" d="M0 -17L-9 -36H9Z" fill="{green}"/>
<g transform="translate({cx} {cy})" fill="{blue}" text-anchor="end">
<circle r="10" stroke="white" stroke-width="2.3"/>
<rect x="-102" y="-83" width="96" height="57" fill="white"/>
<text x="-6" y="-63">Step start</text>
<text x="-6" y="-34">Cost {initial:.0}</text>
</g>
<path transform="translate({bx} {cy})" d="M0 -11L11 0L0 11L-11 0Z" fill="white" stroke="{purple}" stroke-width="3.3"/>
<path transform="translate({bx} {ty})" d="M0 -14L14 0L0 14L-14 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<g text-anchor="start">
<text x="671" y="201" font-size="23">Outside the bound</text>
<g transform="translate(671 {cy})" fill="{purple}">
<text y="-10">1. Reach the bound at <tspan font-style="italic">x</tspan> = {bound:.1}</text>
<text y="23">Model cost {predicted:.2}</text>
</g>
<g transform="translate(671 {ty})" fill="{green}">
<text y="-10">2. Hold <tspan font-style="italic">x</tspan>. Lower <tspan font-style="italic">y</tspan> to {y:.1}</text>
<text y="23">Observed cost {observed:.2}</text>
</g></g>
<text x="580" y="752">From ({x0:.0}, {y0:.0}), the negative gradient points right. At <tspan font-style="italic">y</tspan> = 1, the minimum lies at <tspan font-style="italic">x</tspan> = 1.5, outside the bound.</text>
<text x="580" y="788">On the bound, <tspan font-style="italic">q</tspan>({bound:.1}, <tspan font-style="italic">y</tspan>) = {observed:.2} + (<tspan font-style="italic">y</tspan> − {y:.1})<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> is smallest at </tspan><tspan font-style="italic">y</tspan> = {y:.1}.</text>
<text x="580" y="824">In this step, BOBYQA evaluates the cost only at the endpoint.</text>
</g></svg>"##,bx-34.0,ty-35.0).unwrap();
    SvgPlot {
        svg,
        plotted: 2,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
