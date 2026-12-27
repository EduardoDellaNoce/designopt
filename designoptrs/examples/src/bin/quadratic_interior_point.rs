//! See the product term that Mehrotra's corrector adds to the first step.
//!
//! The cost `(x - 2)^2` decreases up to the bound x = 1. The minimum cost is 1.
//! The slack s = 1 - x measures the remaining distance to that bound.
//! The solver divides the variable part of the cost by 4. The multiplier
//! z = 1 - x/2 then balances the scaled cost slope. At the solution, the
//! product sz must vanish. This condition is complementary slackness.
//!
//! The start x = 0 satisfies feasibility and stationarity with s = z = 1.
//! The homogeneous scale tau stays at 1 on this step. The affine predictor
//! sets the tangent 1 - 3x/2 to zero. This gives x = 2/3. The true product
//! is still 2/9 because the tangent omits the product of the changes in s and z.
//!
//! The embedding adds a second product, tau times kappa. It starts at 1 and
//! the predictor reduces it to zero. The mean product falls from 1 to 1/9.
//! Its cubed ratio sets the centering weight sigma. The corrector solves
//! 1 - 3x/2 + 2/9 = sigma. The solver takes 99.6% of this step to keep a
//! margin from kappa = 0. See [`designopt_point::programming::quadratic_interior_point`].
//!
//! In `decision.svg`, compare the predictor and the corrected step.
//! What would happen if the product term vanished?
//! Run `cargo run -p designopt-examples --bin quadratic_interior_point` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::programming::{
    ProgramBounds, QuadraticInteriorPointOptions, QuadraticProgram, solve_quadratic_program,
};
use ndarray::ArrayView1;
use ndarray::array;

/// Return the slack times the multiplier along the stationary path.
fn product(x: f64) -> f64 {
    (1. - x) * (1. - x / 2.)
}

/// Check the first predictor-corrector pair and the certificate at the minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one interior-point correction.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = ProgramBounds::new(array![f64::NEG_INFINITY], array![1.])?;
    let mut model = QuadraticProgram::new(array![[1.]], array![-4.], bounds)?;
    model.constant = 4.;
    let result = solve_quadratic_program(
        &model,
        array![0.].view(),
        &QuadraticInteriorPointOptions::default(),
    )?;
    explain_steps(&out, &result)?;

    let cost = |p: ArrayView1<'_, f64>| (p[0] - 2.).powi(2);
    let path = recorded_path(
        result.initial_point.view(),
        Some(cost(result.initial_point.view())),
        result
            .history
            .iter()
            .map(|step| (step.iteration, step.point.view(), cost(step.point.view()))),
    );
    let bounds = PointBounds::new(model.bounds.lower.clone(), model.bounds.upper.clone())?;
    show_path(&out, "Quadratic interior point", &path, &bounds, cost, &[])?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::programming::ProgramResult,
) -> Result<()> {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-8;
    if !(result.success
        && result
            .optimality_certificate
            .as_ref()
            .is_some_and(|c| c.certified)
        && near(result.point[0], 1.)
        && result.objective_value.is_some_and(|value| near(value, 1.)))
    {
        return Err(DesignOptError::Numerical(
            "The method must certify x = 1 with cost 1.".into(),
        ));
    }

    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The first step is missing.".into()))?;
    let step = first.interior_point.as_ref().ok_or_else(|| {
        DesignOptError::Numerical("The first step lacks interior-point diagnostics.".into())
    })?;
    let predictor = 1.0_f64 / 1.5;
    let missing = (-predictor) * (-predictor / 2.);
    let centering = (missing / 2.).powi(3);
    let zero = (1. + missing) / 1.5;
    let corrected = (1. + missing - centering) / 1.5;
    let accepted = first.point[0];
    let remaining = product(accepted);
    if !(near(step.tau, 1.)
        && near(step.centering, centering)
        && near(accepted, corrected * step.step_length)
        && near(2. * step.complementarity, remaining + step.tau * step.kappa))
    {
        return Err(DesignOptError::Numerical(
            "The first step must include the predictor's product term.".into(),
        ));
    }

    let percent = 100. * step.step_length;
    say!(
        out,
        "The affine predictor gives x = {predictor:.3} and leaves sz = {missing:.3}."
    );
    say!(
        out,
        "The cubed mean product ratio sets the centering weight to {:.6}.",
        step.centering
    );
    say!(
        out,
        "The corrector gives x = {corrected:.6} before step limiting."
    );
    say!(out, "The solver takes {percent:.3}% of that step.");
    say!(
        out,
        "Step 1 reaches x = {accepted:.6} with sz = {remaining:.6}."
    );
    say!(
        out,
        "Certified x = {:.6} with cost {:.6}.",
        result.point[0],
        result.objective_value.expect("checked cost")
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &step_svg(predictor, zero, corrected, accepted, percent),
        )?;
    }

    say!(
        out,
        "{} after {} iterations. Final design {}.",
        result.status.as_str(),
        result.n_iterations,
        result.point
    );
    Ok(())
}

/// Compare the tangent prediction and the accepted step on the same product curve.
fn step_svg(predictor: f64, zero: f64, corrected: f64, accepted: f64, percent: f64) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let purple = "#7d3776";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let s = r#"<tspan font-style="italic">s</tspan>"#;
    let z = r#"<tspan font-style="italic">z</tspan>"#;
    let sz = r#"<tspan font-style="italic">sz</tspan>"#;
    let title = "Why the interior-point method corrects its prediction";
    let remaining = product(accepted);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="750" viewBox="0 0 1200 750">
<title>{title}</title>
<desc>The tangent predicts zero at x = 2/3, where the true product is 2/9. Adding the missing term shifts the zero to {zero:.3}. After centering and step limiting, the solver reaches x = {accepted:.3} with product {remaining:.3}.</desc>
<rect width="1200" height="750" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="600" y="44" font-size="31">{title}</text>
<g fill="{gray}" font-size="21">
<text x="600" y="95">Minimize ({x} − 2)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> for </tspan>{x} at most 1. At the minimum, the product {sz} must vanish.</text>
<text x="600" y="120">Slack {s} = 1 − {x} measures room to move. The multiplier {z} = 1 − {x}/2 balances the scaled cost slope.</text>
</g>"##
    );

    let baseline = 555.;
    for (left, heading, low, high, top, ticks) in [
        (
            96.,
            "The tangent predicts zero",
            -0.035,
            1.05,
            1.13,
            &[0., 0.5, 1.][..],
        ),
        (
            690.,
            "Closer view of the corrected step",
            0.59,
            1.04,
            0.3,
            &[0., 0.1, 0.2, 0.3][..],
        ),
    ] {
        let px = |value: f64| left + (value - low) * 462. / (high - low);
        let py = |value: f64| baseline - value * 364. / top;
        let center = left + 231.;
        let label = left - 41.;
        write!(
            svg,
            r#"<text x="{center}" y="173" font-size="24">{heading}</text>
<path d="M{left} {baseline}h462" stroke="{gray}" stroke-width="1.6"/>
<text transform="translate({label} 382) rotate(-90)" font-size="21">Product {sz}</text>
<text x="{center}" y="619" font-style="italic" font-size="22">x</text>"#
        )
        .unwrap();
        for &tick in ticks {
            write!(
                svg,
                r#"<text x="{}" y="{}" text-anchor="end" fill="{gray}">{tick:.1}</text>"#,
                left - 6.,
                py(tick) + 6.
            )
            .unwrap();
        }
        let tick = |value: f64, label: &str| {
            format!(
                r#"<text x="{}" y="592" fill="{gray}">{label}</text>"#,
                px(value)
            )
        };
        svg.push_str(&tick(predictor, "2/3"));
        svg.push_str(&tick(1., "1"));

        // The intersection of the end tangents gives the exact quadratic Bézier control point.
        let curve = |a: f64, b: f64| {
            let control = product(a) + (a - 1.5) * (b - a) / 2.;
            format!(
                "M{} {}Q{} {} {} {}",
                px(a),
                py(product(a)),
                px((a + b) / 2.),
                py(control),
                px(b),
                py(product(b))
            )
        };
        let prediction_x = px(predictor);
        let prediction_y = py(product(predictor));
        if low < 0. {
            svg.push_str(&tick(0., "0"));
            let start_x = px(0.);
            let start_y = py(1.);
            let wedge = curve(0., predictor);
            let path = curve(0., 1.);
            write!(svg, r##"<path d="{wedge}V{baseline}Z" fill="#e9eefa"/>
<path d="{path}" fill="none" stroke="{blue}" stroke-width="4"/>
<path d="M{start_x} {start_y}L{prediction_x} {baseline}" stroke="{purple}" stroke-width="3.4" stroke-dasharray="12 5"/>
<path d="M{prediction_x} {prediction_y}V{baseline}" stroke="{ink}" stroke-width="2.7" stroke-dasharray="2.7 5"/>
<circle cx="{start_x}" cy="{start_y}" r="8.5" stroke="white" stroke-width="2"/>
<path transform="translate({prediction_x} {baseline})" d="M-10 -5L-5 -10L0 -5L5 -10L10 -5L5 0L10 5L5 10L0 5L-5 10L-10 5L-5 0Z" fill="{purple}" stroke="white" stroke-width="2"/>
<g text-anchor="start">
<text x="134" y="238">Start</text>
<text x="260" y="294" fill="{blue}">Product (1 − {x})(1 − {x}/2)</text>
<path d="M356 304L292 403" stroke="{blue}" stroke-width="1.4"/>
<text x="409" y="543" text-anchor="start" font-size="20">2/9</text>
<text x="141" y="483" fill="{purple}">Tangent</text>
<text x="141" y="506" fill="{purple}">1 − 3{x}/2</text>
<path d="M219 469L283 436" stroke="{purple}" stroke-width="1.4"/>
</g>"##).unwrap();
        } else {
            let path = curve(low, 1.);
            let tangent_x = px(zero - top / 1.5);
            let zero_x = px(zero);
            let accepted_x = px(accepted);
            let accepted_y = py(remaining);
            let minimum_x = px(1.);
            write!(svg,r#"<path d="{path}" fill="none" stroke="{blue}" stroke-width="4"/>
<path d="M{tangent_x} 191L{zero_x} {baseline}" stroke="{purple}" stroke-width="3.4" stroke-dasharray="12 5"/>

<circle cx="{zero_x}" cy="{baseline}" r="5.6" fill="white" stroke="{purple}" stroke-width="2.5"/>
<path transform="translate({accepted_x} {accepted_y})" d="M0 -13L13 0L0 13L-13 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<path transform="translate({minimum_x} {baseline})" d="M0 -14L3 -4H14L5 2L8 12L0 6L-8 12L-5 2L-14 -4H-3Z" stroke="white" stroke-width="2"/>
<g text-anchor="start">
<text x="706" y="475" fill="{purple}">Tangent + 2/9</text>
<path d="M778 455L820 387" stroke="{purple}" stroke-width="1.4"/>
<text x="933" y="544" fill="{purple}" font-size="20">Zero at {zero:.3}</text>
<text x="934" y="357" fill="{green}">Accepted step 1</text>
<text x="934" y="382" fill="{green}">{x} = {accepted:.3}</text>
<text x="934" y="407" fill="{green}">{sz} = {remaining:.3}</text>
</g>
<text x="1092" y="477">Least cost</text>
<text x="1092" y="501">{x} = 1</text>"#).unwrap();
        }
        let label_x = prediction_x + 20.;
        let label_y = prediction_y - if low < 0. { 42. } else { 30. };
        write!(svg,r#"<circle cx="{prediction_x}" cy="{prediction_y}" r="8.5" fill="white" stroke="{blue}" stroke-width="3.5"/>
<g transform="translate({label_x} {label_y})" fill="{blue}" text-anchor="start">
<text>Predictor</text>
<text y="23">{sz} = 2/9</text>
</g>"#).unwrap();
    }
    write!(
        svg,
        r#"<text x="324" y="668">The 2/9 error is the omitted product of the changes.</text>
<text x="324" y="694">Δ{s} Δ{z} = (−2/3)(−1/3) = 2/9</text>
<text x="918" y="668">Adding 2/9 shifts the zero from 2/3 to 22/27 ({zero:.3}).</text>
<text x="918" y="694">Centering keeps the shifted line positive at {x} = {corrected:.3}.</text>
<text x="918" y="720">A {percent:.1}% step leaves a safety margin at {x} = {accepted:.3}.</text>
</g></svg>"#
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: 7,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
