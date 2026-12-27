//! Compare a Lanczos step with both minima of the same trust-region model.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin trust_region_lanczos`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! Both methods take one step from the origin with a unit trust radius.
//! The quadratic objective is its own model. Its gradient there is g = (1, 0)
//! and its Hessian is B = diag(1, −2).
//!
//! The generalized Lanczos trust-region (GLTR) method builds a subspace from
//! g, B g, B² g, and so on. Here B g = g. No second direction appears.
//! This is Lanczos breakdown. The gradient vanishes at the horizontal
//! minimum (−1, 0). Moving vertically from there would leave the ball.
//! Can we shorten the horizontal step and use the negative vertical curvature?
//!
//! The dense Moré–Sorensen method sees both directions. The shift λ = 2 makes
//! B + λI positive semidefinite and singular. The shifted equation fixes
//! p₁ = −1/3 and leaves p₂ free. In this hard case, either sign of √8/3
//! for p₂ completes a unit step. On the circle the model equals
//! 3(p₁ + 1/3)²/2 − 7/6. Both steps therefore reach the same minimum.
//! The solver evaluates one. The open diamond shows the other by symmetry.
//! See [`designopt_point::trust_region`] for the outer stationarity test.
//!
//! Now solve the elliptical bowl. Its gradient and the Hessian times that
//! gradient span the plane at (-3, 1). The standard plots follow this full run.
//! Try starting at (-3, 2). How many Lanczos vectors are needed then?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::trust_region::{
    GltrStopReason, TrustRegionIteration, TrustRegionOptions, TrustRegionSubproblem, trust_region,
};
use ndarray::{Array1, ArrayView1, array};

/// Evaluate the quadratic in design coordinates, which equal steps from the origin.
fn objective(p: ArrayView1<'_, f64>) -> f64 {
    p[0] + p[0].powi(2) / 2.0 - p[1].powi(2)
}

/// Give Lanczos only products and Moré–Sorensen the full Hessian of the same model.
fn trial(subproblem: TrustRegionSubproblem) -> Result<TrustRegionIteration> {
    let mut matrix = |_: ArrayView1<'_, f64>| Ok(array![[1., 0.], [0., -2.]]);
    let mut product = |_: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| Ok(array![v[0], -2. * v[1]]);
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x)),
        array![0., 0.].view(),
        &PointBounds::new(array![-2., -2.], array![2., 2.])?,
        &TrustRegionOptions {
            subproblem,
            max_iterations: 1,
            initial_radius: 1.0,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![1. + x[0], -2. * x[1]])),
        if subproblem == TrustRegionSubproblem::MoreSorensen {
            Some(&mut matrix)
        } else {
            None
        },
        if subproblem == TrustRegionSubproblem::Gltr {
            Some(&mut product)
        } else {
            None
        },
        None,
    )?;
    result.history.into_iter().next().ok_or_else(|| {
        DesignOptError::Numerical(format!(
            "No {} trial. {}",
            subproblem.as_str(),
            result.message
        ))
    })
}

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

/// Compare the two diagnostic steps and solve a positive definite quadratic.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Compare Lanczos and dense Moré–Sorensen steps on a quadratic with negative curvature.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        array![-3.0, 1.0].view(),
        &bounds,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Gltr,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 1.0), 8.0 * (x[1] - 2.0)])),
        None,
        Some(&mut |_: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
            Ok(array![2.0 * v[0], 8.0 * v[1]])
        }),
        None,
    )?;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The bowl comparison needs one trial.".into()))?;
    say!(
        out,
        "Lanczos vectors on the first bowl trial = {}",
        first.gltr_iterations
    );
    let target = array![1.0, 2.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {:.6}   cost {:.5e}   distance to {target} = {distance:.3e}",
        result.point,
        bowl(result.point.view())
    );
    if !result.success || !distance.is_finite() || distance > 1e-6 {
        return Err(DesignOptError::Numerical(
            "Lanczos missed the bowl minimum.".into(),
        ));
    }
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| step.search_direction.view())
        .collect();
    show_path(
        &out,
        "Lanczos trust region",
        &result.trajectory(),
        &bounds,
        bowl,
        &directions,
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let gltr = trial(TrustRegionSubproblem::Gltr)?;
    let dense = trial(TrustRegionSubproblem::MoreSorensen)?;
    let horizontal = &gltr.search_direction;
    if !(gltr.step_accepted
        && gltr.gltr_iterations == 1
        && gltr.counts.hessian_vector_products == 1
        && gltr.gltr_stop_reason == GltrStopReason::Breakdown
        && gltr.subspace_converged == Some(true)
        && gltr.ball_optimal.is_none()
        && (horizontal[0] + 1.0).abs() < 1e-12
        && horizontal[1].abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "Lanczos must stop at the horizontal minimum after one product.".into(),
        ));
    }
    let step = &dense.search_direction;
    if !(dense.step_accepted
        && dense.hard_case == Some(true)
        && dense.ball_optimal == Some(true)
        && dense.lambda_ == Some(2.0)
        && (step[0] + 1.0 / 3.0).abs() < 1e-12
        && (step[1].abs() - 8.0_f64.sqrt() / 3.0).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "Moré–Sorensen must recover one of the two minima on the ball.".into(),
        ));
    }
    let mirror = array![step[0], -step[1]];
    say!(
        out,
        "Lanczos stops after one vector. The horizontal minimum at {horizontal:.3} gives m = {:.3}.",
        gltr.trial_objective_value.expect("accepted trial")
    );
    say!(
        out,
        "Moré–Sorensen takes the hard-case step {step:.3} with shift {} and m = {:.3}.",
        dense.lambda_.expect("checked shift"),
        dense.trial_objective_value.expect("accepted trial")
    );
    say!(
        out,
        "By symmetry, the reflected step {mirror:.3} gives the same minimum on the ball."
    );
    out.write_svg(
        "trust_region_lanczos.svg",
        &steps_svg(&gltr, &dense, &mirror),
    )?;
    Ok(())
}

/// Draw the trust circle and the model contours with equal scales on both axes.
fn steps_svg(
    gltr: &TrustRegionIteration,
    dense: &TrustRegionIteration,
    mirror: &Array1<f64>,
) -> SvgPlot {
    let scale = 242.0;
    let x = |p: f64| 478.0 + scale * p;
    let y = |p: f64| 327.0 - scale * p;
    let radius = gltr.trust_radius;
    let circle = scale * radius;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.76));
    let purple = hex(darker_color(item_color(3), 0.85));
    let ink = "#12283d";
    let title = "Here Lanczos misses the negative vertical curvature";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="650" viewBox="0 0 900 650">
<title>{title}</title><desc>The horizontal Lanczos step reaches a stationary point. The dense step reaches a lower model value. The open diamond marks its equally optimal reflection.</desc>
<rect width="900" height="650" fill="white"/>
<defs><clipPath id="ball"><circle cx="478" cy="327" r="{circle}"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="30" font-size="25">{title}</text>
<text x="450" y="60" fill="#354861">Gray contours show the model m(p) <tspan stroke="#354861" stroke-width="0.65">=</tspan> p<tspan dy="4" font-size="14">1</tspan><tspan dy="-4"> <tspan stroke="#354861" stroke-width="0.65">+</tspan> p</tspan><tspan dy="4" font-size="14">1</tspan><tspan dy="-11" font-size="14">2</tspan><tspan dy="7"> <tspan stroke="#354861" stroke-width="0.65">/</tspan> 2 </tspan><tspan stroke="#354861" stroke-width="0.65">−</tspan><tspan> p</tspan><tspan dy="4" font-size="14">2</tspan><tspan dy="-11" font-size="14">2</tspan></text>
<text x="478" y="630" font-size="19">Step component p<tspan dy="4" font-size="14">1</tspan></text>
<text transform="translate(24 327) rotate(-90)" font-size="19">Step component p<tspan dy="4" font-size="14">2</tspan></text>
<g font-size="16">"##
    );
    for tick in [-1.0_f64, -0.5, 0., 0.5, 1.] {
        let label = tick.to_string().replace(
            '-',
            r##"<tspan stroke="#12283d" stroke-width="0.65">−</tspan>"##,
        );
        write!(
            svg,
            r##"<text x="{}" y="598">{label}</text>
<text x="76" y="{}" text-anchor="end">{label}</text>
<path d="M86 {}H102" stroke="#b3bfce"/>"##,
            x(tick),
            y(tick) + 5.0,
            y(tick)
        )
        .unwrap();
    }
    write!(
        svg,
        r##"</g><circle cx="478" cy="327" r="{circle}" fill="#edf5fb"/>
<g clip-path="url(#ball)" fill="none" stroke="#a8b7c8" stroke-width="1.4">"##
    )
    .unwrap();
    // At level m, p₂² = p₁ + p₁²/2 − m. Sample more densely near the first
    // real point of each branch, where the curve can have a vertical tangent.
    for level in [-1.0_f64, -0.5, 0., 0.5, 1.] {
        let left = (1.0 + 2.0 * level).max(0.0).sqrt() - 1.0;
        for sign in [-1.0, 1.0] {
            svg.push_str(r#"<path d=""#);
            for i in 0..=128 {
                let t = f64::from(i) / 128.0;
                let command = if i == 0 { 'M' } else { 'L' };
                let p1 = left + (1.0 - left) * t * t;
                let p2 = sign * (p1 + p1 * p1 / 2.0 - level).max(0.0).sqrt();
                write!(svg, "{command}{:.2} {:.2}", x(p1), y(p2)).unwrap();
            }
            svg.push_str(r#""/>"#);
        }
    }
    let halo =
        r##"stroke="#edf5fb" stroke-width="5" stroke-linejoin="round" paint-order="stroke""##;
    write!(svg, r##"</g><circle cx="478" cy="327" r="{circle}" fill="none" stroke="{ink}" stroke-width="2.2"/>
<path d="M676 179L727 150" stroke="{ink}" stroke-width="1.4"/>
<text x="740" y="145" text-anchor="start">Trust boundary<tspan x="740" dy="23">Radius {radius}</tspan></text>
<path d="M{} 327H{}" stroke="{purple}" stroke-width="2.6" stroke-dasharray="9 6"/>
<rect x="500" y="293" width="192" height="23" fill="#edf5fb"/>
<rect x="500" y="343" width="169" height="23" fill="#edf5fb"/>
<text x="503" y="308" text-anchor="start" font-size="17" fill="{purple}" {halo}>Lanczos subspace p<tspan dy="4" font-size="14">2</tspan><tspan dy="-4"> <tspan stroke="{purple}" stroke-width="0.65">=</tspan> 0</tspan></text>
<text x="502" y="359" text-anchor="start" {halo}>Start, gradient (1, 0)</text>"##, x(-radius), x(radius)).unwrap();
    for (level, p1) in [
        (-1., -0.45_f64),
        (-0.5, -0.59),
        (0., 0.30),
        (0.5, 0.56),
        (1., 0.81),
    ] {
        let p2 = (p1 + p1 * p1 / 2.0 - level).sqrt();
        let label = level.to_string().replace(
            '-',
            r##"<tspan stroke="#44576c" stroke-width="0.65">−</tspan>"##,
        );
        write!(
            svg,
            r##"<g transform="translate({} {})"><rect x="-18" y="-10" width="36" height="20" fill="#edf5fb"/><text y="5" fill="#44576c" font-size="16">{label}</text></g>"##,
            x(p1),
            y(p2)
        )
        .unwrap();
    }

    let (a, b) = (x(gltr.starting_point[0]), y(gltr.starting_point[1]));
    for (step, color) in [
        (&gltr.search_direction, &purple),
        (&dense.search_direction, &blue),
    ] {
        let (u, v) = (x(step[0]), y(step[1]));
        let angle = (v - b).atan2(u - a).to_degrees();
        write!(
            svg,
            r#"<path d="M{a} {b}L{u} {v}" stroke="{color}" stroke-width="3.5"/>
<path transform="translate({u} {v}) rotate({angle})" d="M-9 0L-25 -7V7Z" fill="{color}"/>"#
        )
        .unwrap();
    }
    let value = |trial: &TrustRegionIteration, color: &str| {
        format!(
            "{:.3}",
            trial.trial_objective_value.expect("accepted trial")
        )
        .replace(
            '-',
            &format!(r#"<tspan stroke="{color}" stroke-width="0.65">−</tspan>"#),
        )
    };
    write!(svg, r#"<circle cx="{a}" cy="{b}" r="6.5" fill="{ink}" stroke="white" stroke-width="1.5"/>
<rect x="{}" y="{}" width="16" height="16" fill="{purple}" stroke="white" stroke-width="1.5"/>
<text x="215" y="321" text-anchor="end" fill="{purple}">Lanczos step<tspan x="215" dy="24">m <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {}</tspan></text>"#,
        x(gltr.search_direction[0]) - 8.0, y(gltr.search_direction[1]) - 8.0, value(gltr, &purple)).unwrap();
    for (point, label, fill) in [
        (&dense.search_direction, "Moré–Sorensen step", blue.as_str()),
        (mirror, "Equal minimum (mirror)", "white"),
    ] {
        let (u, v) = (x(point[0]), y(point[1]));
        write!(svg, r#"<path d="M294 {v}H{}" stroke="{blue}" stroke-width="1.5"/>
<path transform="translate({u} {v})" d="M0 -9L9 0L0 9L-9 0Z" fill="{fill}" stroke="{blue}" stroke-width="2.6"/>
<text x="282" y="{}" text-anchor="end" fill="{blue}">{label}<tspan x="282" dy="24">m <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {}</tspan></text>"#,
        u - 15.0, v - 5.0, value(dense, &blue)).unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
