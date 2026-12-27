//! See why a reflected least-squares step can beat stopping at a bound.
//!
//! The residuals are `x1 + x2 - 1` and `x2 - 2`. Increasing x2 reduces the
//! second error at the start. Keeping the first error small then pushes x1
//! below its lower bound.
//!
//! At the origin, the negative gradient points away from the only bound.
//! The reflective scaling is the identity. Both residuals are affine, so the
//! linearized model gives the exact cost. Its minimum fits the trust radius
//! but violates the bound. At first contact the solver reverses the horizontal
//! direction and minimizes the model along the reflected ray. Here that gives
//! a larger decrease than shortening the step or following the negative gradient.
//! Only the chosen endpoint goes to the residual callback as a trial.
//! See [`designopt_point::trust_region_reflective`] for the general model.
//!
//! Inspect the first two trials with `--diagnostics`. Does the reflection repeat?
//! Run `cargo run -p designopt-examples --bin trust_region_reflective` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::trust_region_reflective::{
    ReflectiveStepKind, TrustRegionReflectiveIteration, TrustRegionReflectiveOptions,
    trust_region_reflective,
};
use ndarray::{Array1, ArrayView1, array};

/// Reconstruct first contact and check the reflected ray against the recorded trial.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Compare stopping at the first bound with reflecting the step.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let matrix = array![[1.0, 1.0], [0.0, 1.0]];
    let bounds = PointBounds::new(
        array![-0.1, f64::NEG_INFINITY],
        array![f64::INFINITY, f64::INFINITY],
    )?;
    let fit = trust_region_reflective(
        &mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) - array![1.0, 2.0]),
        array![0.0, 0.0].view(),
        Some(&bounds),
        &TrustRegionReflectiveOptions {
            initial_radius: 3.0,
            ..Default::default()
        },
        Some(&mut |_: ArrayView1<'_, f64>| Ok(matrix.clone())),
        None,
    )?;
    explain_steps(&out, &bounds, &fit)?;

    let residual = matrix.dot(&fit.point) - array![1., 2.];
    say!(
        out,
        "{} after {} trials and {} residual evaluations. Residuals {residual:.4}",
        fit.status.as_str(),
        fit.n_iterations,
        fit.counts.objective
    );
    let directions: Vec<_> = fit
        .history
        .iter()
        .map(|trial| {
            trial
                .search_direction
                .as_ref()
                .expect("retained direction")
                .view()
        })
        .collect();
    if out.diagnostics() {
        for trial in &fit.history {
            say!(
                out,
                "Trial {}   {:?}   point {:.6}   cost {:.5e}   accepted {}",
                trial.iteration,
                trial.step_kind,
                trial.trial_point,
                trial.trial_objective,
                trial.step_accepted
            );
        }
    }
    show_path(
        &out,
        "Trust region reflective",
        &fit.trajectory(),
        &bounds,
        |x| {
            let residual = matrix.dot(&x) - array![1., 2.];
            0.5 * residual.dot(&residual)
        },
        &directions,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    fit: &designopt_point::least_squares::LeastSquaresResult<TrustRegionReflectiveIteration>,
) -> Result<()> {
    let first = fit.history.first().ok_or_else(|| {
        DesignOptError::Numerical(format!("No reflective trial. {}", fit.message))
    })?;
    let jacobian = first.jacobian.as_ref().expect("retained Jacobian");
    let start = &first.starting_point;
    // Back substitution in J p = -r gives the unconstrained proposal.
    let vertical = -first.residuals[1] / jacobian[(1, 1)];
    let horizontal = (-first.residuals[0] - jacobian[(0, 1)] * vertical) / jacobian[(0, 0)];
    let step = array![horizontal, vertical];
    let proposal = start + &step;
    let fraction = bounds.maximum_step(start.view(), step.view())?;
    let contact = start + fraction * &step;
    let reflected = array![-horizontal, vertical];
    // Along the reflected ray the residual is r_contact + t J reflected.
    let at_contact = &first.residuals + jacobian.dot(&(&contact - start));
    let rate = jacobian.dot(&reflected);
    let t = -at_contact.dot(&rate) / rate.dot(&rate);
    let expected = &contact + t * &reflected;
    let contact_cost = 0.5 * at_contact.dot(&at_contact);
    if !(fraction > 0.0
        && fraction < 1.0
        && horizontal.hypot(vertical) < first.trust_radius
        && t > 0.0
        && first.step_accepted
        && first.step_kind == ReflectiveStepKind::Reflected
        && (&first.trial_point - &expected)
            .iter()
            .all(|d| d.abs() < 1e-12)
        && first.trial_objective < contact_cost
        && first.counts.objective == 2)
    {
        return Err(DesignOptError::Numerical(
            "The first trial must reflect at the lower bound and improve on first contact.".into(),
        ));
    }
    // At the lower bound the best x2 is the mean of the targets 1.1 and 2.
    let lower = bounds.lower()[0];
    let minimum = array![lower, (1.0 - lower + 2.0) / 2.0];
    if !fit.success || !(&fit.point - &minimum).iter().all(|d| d.abs() < 1e-7) {
        return Err(DesignOptError::Numerical(format!(
            "The solver missed the bounded minimum. {}",
            fit.message
        )));
    }
    say!(
        out,
        "The path to {proposal:.2} meets the lower bound at {contact:.2}."
    );
    say!(
        out,
        "Reflection changes the direction from {step:.2} to {reflected:.2}."
    );
    say!(
        out,
        "Stopping at first contact would give a cost of {contact_cost:.4}."
    );
    say!(
        out,
        "The solver accepts {:.4} with a cost of {:.4}.",
        first.trial_point,
        first.trial_objective
    );
    say!(
        out,
        "The final cost is {:.4} at {:.4}.",
        fit.objective_value.expect("converged fit"),
        fit.point
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &reflection_svg(first, &proposal, &contact, contact_cost),
        )?;
    }
    Ok(())
}

/// Map residual circles to cost ellipses. Both design axes use 200 pixels per unit.
fn reflection_svg(
    first: &TrustRegionReflectiveIteration,
    proposal: &Array1<f64>,
    contact: &Array1<f64>,
    contact_cost: f64,
) -> SvgPlot {
    let x = |v: f64| 470.0 + 200.0 * v;
    let y = |v: f64| 570.0 - 200.0 * v;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let (px, py) = point(proposal);
    let (bx, by) = point(contact);
    let (sx, sy) = point(&first.starting_point);
    let (ax, ay) = point(&first.trial_point);
    let angle = (ay - by).atan2(ax - bx).to_degrees();
    let length = (ay - by).hypot(ax - bx);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let good_text = hex(darker_color(GOOD_COLOR, 0.75));
    let blue = "#245888";
    let ink = "#12283d";
    let grey = "#526174";
    let shade = "#f0f2f5";
    let title = "Reflection reverses only the horizontal direction";
    let plus = r##"<tspan stroke="#354861" stroke-width="0.65">+</tspan>"##;
    let minus = r##"<tspan stroke="#354861" stroke-width="0.65">−</tspan>"##;
    let x1 = r#"x<tspan dy="4" font-size="13">1</tspan>"#;
    let x2 = r#"x<tspan dy="4" font-size="13">2</tspan>"#;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="720" viewBox="0 0 900 720">
<title>{title}</title>
<desc>The dashed proposal crosses the lower bound. The solver reverses the horizontal direction at first contact and accepts a lower cost on the reflected ray.</desc>
<defs><clipPath id="plot"><rect x="70" y="80" width="800" height="570"/></clipPath></defs>
<rect width="900" height="720" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="30" font-size="24">{title}</text>
<text x="450" y="59" fill="#354861">Cost contours for F(x) <tspan stroke="#354861" stroke-width="0.65">=</tspan> [({x1}<tspan dy="-4"> {plus} {x2}</tspan><tspan dy="-4"> {minus} 1)</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7"> {plus} ({x2}</tspan><tspan dy="-4"> {minus} 2)</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7">] / 2</tspan></text>
<g clip-path="url(#plot)">
<path d="M70 80H{bx}V650H70Z" fill="{shade}"/>
<g fill="none" stroke="#b5bfcc" stroke-width="1.2" transform="matrix(1 0 1 1 {px} {py})">"##
    );
    // Relative to the proposal, x1 = r1 - r2 and x2 = r2.
    // The screen reverses the vertical coordinate, so the shear has positive sign.
    for cost in [0.1_f64, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
        let radius = 200.0 * (2.0 * cost).sqrt();
        write!(svg, r#"<circle r="{radius}"/>"#).unwrap();
    }
    let bound = format!("{:.1}", contact[0]).replace(
        '-',
        &format!(r#"<tspan stroke="{blue}" stroke-width="0.65">−</tspan>"#),
    );
    write!(svg,r##"</g>
<path d="M{bx} 80V650" stroke="{blue}" stroke-width="2.5"/>
<path d="M{bx} {by}L{px} {py}" stroke="{grey}" stroke-width="2.6" stroke-dasharray="9 6"/>
<path d="M{sx} {sy}L{bx} {by}" stroke="{purple}" stroke-width="4" fill="none"/>
<path transform="translate({ax} {ay}) rotate({angle})" d="M-{length} 0H-17" stroke="{purple}" stroke-width="4"/>
<path transform="translate({ax} {ay}) rotate({angle})" d="M-9 0L-25 -7V7Z" fill="{purple}"/>
<circle cx="{sx}" cy="{sy}" r="8" stroke="white" stroke-width="2"/>
<circle cx="{bx}" cy="{by}" r="8" fill="white" stroke="{blue}" stroke-width="3"/>
<path transform="translate({px} {py})" d="M-7 -7L7 7M-7 7L7 -7" stroke="{grey}" stroke-width="5"/>
<path transform="translate({ax} {ay})" d="M0 -11L11 0L0 11L-11 0Z" fill="{green}" stroke="white" stroke-width="2"/>
</g>
<g fill="{shade}">
<rect x="94" y="355" width="192" height="28"/>
<rect x="169" y="104" width="203" height="50"/>
<rect x="229" y="512" width="205" height="50"/>
</g>
<rect x="478" y="551" width="107" height="50" fill="white"/>
<rect x="563" y="308" width="204" height="49" fill="white"/>
<rect x="465" y="101" width="216" height="31" fill="white"/>
<text x="471" y="122" text-anchor="start" fill="{blue}">Lower bound {x1}<tspan dy="-4"> <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {bound}</tspan></text>
<text x="100" y="375" text-anchor="start" fill="{grey}" stroke="{shade}" stroke-width="6" paint-order="stroke">Below the lower bound</text>"##).unwrap();
    let start_cost = 0.5 * first.residuals.dot(&first.residuals);
    let jacobian = first.jacobian.as_ref().expect("retained Jacobian");
    let at_proposal = &first.residuals + jacobian.dot(&(proposal - &first.starting_point));
    for (tx, ty, anchor, label, cost_label, cost, color, halo) in [
        (
            px,
            py - 48.0,
            "middle",
            "Unconstrained proposal",
            "Model cost",
            0.5 * at_proposal.dot(&at_proposal),
            grey,
            shade,
        ),
        (
            bx - 20.0,
            by,
            "end",
            "Stopping at first contact",
            "Model cost",
            contact_cost,
            blue,
            shade,
        ),
        (
            sx + 20.0,
            sy,
            "start",
            "Start",
            "Cost",
            start_cost,
            ink,
            "white",
        ),
        (
            ax + 20.0,
            ay - 9.0,
            "start",
            "Accepted ray minimum",
            "Cost",
            first.trial_objective,
            &good_text,
            "white",
        ),
    ] {
        write!(svg,r#"<text x="{tx}" y="{ty}" text-anchor="{anchor}" fill="{color}" stroke="{halo}" stroke-width="5" stroke-linejoin="round" paint-order="stroke">{label}<tspan x="{tx}" dy="23">{cost_label} {cost:.3}</tspan></text>"#).unwrap();
    }
    for i in -4..=4 {
        let tick = f64::from(i) / 2.0;
        let label = tick.to_string().replace(
            '-',
            r##"<tspan stroke="#12283d" stroke-width="0.65">−</tspan>"##,
        );
        write!(
            svg,
            r#"<text x="{}" y="675" font-size="16">{label}</text>"#,
            x(tick)
        )
        .unwrap();
        if i >= 0 {
            write!(
                svg,
                r#"<text x="58" y="{}" text-anchor="end" font-size="16">{label}</text>"#,
                y(tick) + 5.0
            )
            .unwrap();
        }
    }
    write!(
        svg,
        r#"<text x="470" y="705">First variable {x1}</text>
<text transform="translate(22 365) rotate(-90)">Second variable {x2}</text>
</g></svg>"#
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
