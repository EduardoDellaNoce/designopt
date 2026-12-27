//! Follow the first dogleg step from the origin to the trust boundary.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin trust_region_dogleg`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! The quadratic objective is its own model. Its minimum, the Newton point, lies
//! outside the first trust region. How far can the solver go on this trial?
//!
//! The negative gradient points along the steepest initial decrease. The Cauchy
//! point minimizes the model along that ray inside the trust region. Here the
//! minimum lies strictly inside. The path turns toward the Newton point and
//! meets the trust boundary on its second segment. The solver evaluates the
//! objective at this endpoint. The bend only enters the model calculation.
//! The exact prediction lets the solver expand the radius for the next trial.
//! See [`designopt_point::trust_region`] for the acceptance and radius rules.
//!
//! Inspect the next trial. Does the Newton step fit inside the larger radius?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::trust_region::{
    TrustRegionIteration, TrustRegionOptions, TrustRegionSubproblem, trust_region,
};
use ndarray::{Array1, ArrayView1, array};

/// Evaluate the quadratic in design coordinates, which equal steps from the origin.
fn objective(p: ArrayView1<'_, f64>) -> f64 {
    (p[0] - 2.0).powi(2) / 2.0 + 2.0 * (p[1] - 0.5).powi(2)
}

/// Check the first trial against the dogleg geometry and the solution against the model minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow the dogleg path on a quadratic model with a trust radius of 1.5.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x)),
        array![0.0, 0.0].view(),
        &bounds,
        &TrustRegionOptions {
            subproblem: TrustRegionSubproblem::Dogleg,
            initial_radius: 1.5,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0] - 2.0, 4.0 * x[1] - 2.0])),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![[1.0, 0.0], [0.0, 4.0]])),
        None,
        None,
    )?;

    explain_steps(&out, &result)?;

    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| step.search_direction.view())
        .collect();
    show_path(
        &out,
        "Dogleg trust region",
        &result.trajectory(),
        &bounds,
        objective,
        &directions,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::trust_region::TrustRegionResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(format!("No dogleg trial. {}", result.message)))?;
    let g = first.gradient.as_ref().expect("retained gradient");
    let h = first.hessian.as_ref().expect("retained dense Hessian");
    // Minimize m(-t g) for the bend. The diagonal Hessian gives H p = -g component by component.
    let cauchy = -g * (g.dot(g) / g.dot(&h.dot(g)));
    let newton = -g / h.diag();
    let step = &first.search_direction;
    // Solve ||cauchy + t (newton - cauchy)||² = radius² for the positive root.
    let segment = &newton - &cauchy;
    let a = segment.dot(&segment);
    let b = cauchy.dot(&segment);
    let c = cauchy.dot(&cauchy) - first.trust_radius.powi(2);
    let fraction = ((b * b - a * c).sqrt() - b) / a;
    let expected = &cauchy + fraction * segment;
    if !(first.step_accepted
        && fraction > 0.0
        && fraction < 1.0
        && (step - &expected).iter().all(|d| d.abs() < 1e-12)
        && (step[0].hypot(step[1]) - first.trust_radius).abs() < 1e-12
        && first
            .reduction_ratio
            .is_some_and(|ratio| (ratio - 1.0).abs() < 1e-12)
        && first.next_trust_radius > first.trust_radius)
    {
        return Err(DesignOptError::Numerical(
            "The first trial must reach the boundary on the second segment and expand the radius."
                .into(),
        ));
    }
    if !result.success || !(&result.point - &newton).iter().all(|d| d.abs() < 1e-12) {
        return Err(DesignOptError::Numerical(
            "The solver did not reach the quadratic minimum.".into(),
        ));
    }

    say!(
        out,
        "The Cauchy point {cauchy:.2} lies inside the trust radius of {}.",
        first.trust_radius
    );
    say!(
        out,
        "The solver takes {:.1}% of the segment toward {newton:.2}.",
        100.0 * fraction
    );
    say!(
        out,
        "The accepted step {step:.4} reduces the objective by {:.4}.",
        first.actual_reduction.expect("accepted trial")
    );
    say!(
        out,
        "The radius grows to {}. The solver reaches {:.2} in {} trials.",
        first.next_trust_radius,
        result.point,
        result.n_iterations
    );
    if out.folder().is_some() {
        out.write_svg(
            "trust_region_dogleg.svg",
            &dogleg_svg(first, &cauchy, &newton),
        )?;
    }
    say!(
        out,
        "Final cost {:.5e}   minimum 0 at (2, 0.5)",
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

/// Draw the exact level ellipses and the trust circle with the same scale in both directions.
fn dogleg_svg(first: &TrustRegionIteration, cauchy: &Array1<f64>, newton: &Array1<f64>) -> SvgPlot {
    let step = &first.search_direction;
    let origin = &first.starting_point;
    let scale = 220.0;
    let x = |p: f64| 145.0 + scale * p;
    let y = |p: f64| 435.0 - scale * p;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let (nx, ny) = point(newton);
    let (sx, sy) = point(step);
    let radius = first.trust_radius;
    let circle = scale * radius;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let good_text = hex(darker_color(GOOD_COLOR, 0.75));
    let ink = "#12283d";
    let title = "The trust boundary cuts the dogleg path before the Newton point";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="760" height="560" viewBox="0 0 760 560">
<title>{title}</title><desc>The first step follows the negative gradient, then turns toward the model minimum. The dashed segment lies outside the trust region.</desc>
<rect width="760" height="560" fill="white"/>
<defs><clipPath id="plot"><rect x="70" y="65" width="660" height="435"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="15">
<text x="380" y="25" font-size="19">{title}</text>
<text x="380" y="50" fill="#354861">Model and objective coincide here.   m(p) = (p<tspan dy="3" font-size="12">1</tspan><tspan dy="-3"> <tspan stroke="#354861" stroke-width="0.35">−</tspan> 2)</tspan><tspan dy="-6" font-size="12">2</tspan><tspan dy="6"> / 2 + 2 (p</tspan><tspan dy="3" font-size="12">2</tspan><tspan dy="-3"> <tspan stroke="#354861" stroke-width="0.35">−</tspan> 0.5)</tspan><tspan dy="-6" font-size="12">2</tspan></text>
<g clip-path="url(#plot)">
<circle cx="145" cy="435" r="{circle}" fill="#edf5fb"/>
<path d="M70 435H730 M145 65V500" stroke="#9ba9b9"/>
<g fill="none" stroke="#b5bfcc">"##
    );
    // The level m has semiaxes sqrt(2m) and sqrt(m/2) about the Newton point.
    for level in [0.5_f64, 1.0, 1.5, 2.0, 2.5] {
        let rx = scale * (2.0 * level).sqrt();
        let ry = rx / 2.0;
        write!(svg, r#"<ellipse cx="{nx}" cy="{ny}" rx="{rx}" ry="{ry}"/>"#).unwrap();
    }
    write!(
        svg,
        r##"</g><circle cx="145" cy="435" r="{circle}" fill="none" stroke="{blue}" stroke-width="2.5"/>
<path d="M{sx} {sy}L{nx} {ny}" stroke="#526174" stroke-width="2.3" stroke-dasharray="7 5"/>
</g>
<g font-size="14">"##
    ).unwrap();
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] {
        write!(svg, r#"<text x="{}" y="519">{tick}</text>"#, x(tick)).unwrap();
        if tick <= 1.5 {
            write!(
                svg,
                r#"<text x="60" y="{}" text-anchor="end">{tick}</text>"#,
                y(tick) + 5.0
            )
            .unwrap();
        }
    }
    svg.push_str(r#"</g>
<text x="400" y="545" font-size="16">Step component p<tspan dy="3" font-size="12">1</tspan></text>
<text transform="translate(21 282) rotate(-90)" font-size="16">Step component p<tspan dy="3" font-size="12">2</tspan></text>"#);

    for (from, to) in [(origin, cauchy), (cauchy, step)] {
        let (a, b) = point(from);
        let (c, d) = point(to);
        let angle = (d - b).atan2(c - a).to_degrees();
        write!(
            svg,
            r#"<path d="M{a} {b}L{c} {d}" stroke="{purple}" stroke-width="3.5"/>
<path transform="translate({c} {d}) rotate({angle})" d="M-5 0L-18 -6V6Z" fill="{purple}"/>"#
        )
        .unwrap();
    }
    let halo = r#"stroke="white" stroke-width="4" stroke-linejoin="round" paint-order="stroke""#;
    write!(
        svg,
        r##"<text x="163" y="91" text-anchor="start" fill="{blue}" {halo}>Trust boundary, radius {radius}</text>
<text transform="translate(216 336) rotate(-45)" fill="{purple}" {halo}>Negative gradient</text>
<text transform="translate(367 299) rotate(14)" fill="{purple}" {halo}>Toward Newton</text>
<text transform="translate(527 290) rotate(14)" fill="#526174" {halo}>Unused segment</text>"##
    )
    .unwrap();
    for level in [0.5_f64, 1.0, 1.5, 2.0, 2.5] {
        let top = y(newton[1] + (level / 2.0).sqrt());
        write!(
            svg,
            r##"<rect x="{}" y="{}" width="24" height="16" fill="white"/>
<text x="{nx}" y="{}" font-size="14" fill="#526174">{level}</text>"##,
            nx - 12.0,
            top - 8.0,
            top + 5.0
        )
        .unwrap();
    }
    for (p, label, color, dx, dy) in [
        (origin, "Start", ink, 36., 24.),
        (cauchy, "Cauchy point", &purple, 0., -40.),
        (step, "Accepted step", &good_text, 49., -49.),
        (newton, "Newton point", ink, 0., 25.),
    ] {
        let (u, v) = point(p);
        let (tx, ty) = (u + dx, v + dy);
        write!(svg, r#"<text x="{tx}" y="{ty}" fill="{color}" {halo}>{label}<tspan x="{tx}" dy="18">m = {:.2}</tspan></text>"#, objective(p.view())).unwrap();
    }
    for (p, color) in [(origin, ink), (cauchy, &purple)] {
        let (u, v) = point(p);
        write!(
            svg,
            r#"<circle cx="{u}" cy="{v}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>"#
        )
        .unwrap();
    }
    write!(svg, r#"<path transform="translate({sx} {sy})" d="M0 -9L9 0L0 9L-9 0Z" fill="{green}" stroke="white" stroke-width="1.5"/>
<path transform="translate({nx} {ny})" d="M-6 -6L6 6M-6 6L6 -6" stroke="{ink}" stroke-width="4"/>
</g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
