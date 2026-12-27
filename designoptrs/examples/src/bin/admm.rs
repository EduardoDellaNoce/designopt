//! See why polishing can increase the cost and still improve the answer.
//!
//! The alternating direction method of multipliers (ADMM) minimizes
//! `f(x) = (x - 2)^2` subject to `x <= 1`. The feasible point closest to 2
//! is 1, so the minimum cost is 1.
//!
//! ADMM uses a design x and a copy z that respects the bound. Here z stays at 1
//! after the first projection. The primal residual `|x - z|` measures disagreement.
//! The dual residual `|2(x - 2) + y|` measures how closely the bound multiplier y
//! balances the cost slope. A loose residual limit makes the violation visible.
//!
//! Polishing treats the projected bound as an equality. At x = 1 the multiplier
//! is 2. Adding `2(x - 1)` to the cost gives `(x - 1)^2 + 1`. This expression
//! never exceeds the cost for feasible x and has minimum 1. The lower bound
//! equals the feasible cost, so the duality gap is zero.
//! See [`designopt_point::programming::admm`] for the algorithm.
//!
//! The history plots show the start at zero and the splits at their iteration numbers.
//! The next position shows the polished result. Polishing adds no splitting iteration.
//! Find the first split that passes both residual tests in `decision.svg`.
//! Why is the polished design more expensive?
//! Run `cargo run -p designopt-examples --bin admm` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, BLUE, FONT_FAMILY, GOOD_COLOR, PURPLE, darker_color};
use designopt_point::PointBounds;
use designopt_point::programming::{
    AdmmOptions, ProgramBounds, ProgramResult, QuadraticProgram, solve_quadratic_program,
};
use ndarray::ArrayView1;
use ndarray::array;

/// Compare the last recorded splitting step with the certified solution.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare ADMM residuals with a polished solution.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = ProgramBounds::new(array![f64::NEG_INFINITY], array![1.])?;
    let mut program = QuadraticProgram::new(array![[1.]], array![-4.], bounds)?;
    program.constant = 4.;
    let options = AdmmOptions {
        rho: 1.,
        sigma: 0.25,
        relaxation: 1.25,
        absolute_tolerance: 0.1,
        relative_tolerance: 0.,
        ..Default::default()
    };
    let result = solve_quadratic_program(&program, array![0.].view(), &options)?;
    explain_steps(&out, &options, &result)?;

    let cost = |p: ArrayView1<'_, f64>| (p[0] - 2.).powi(2);
    // Polishing changes the returned design after the last recorded split.
    let last = result.history.last().expect("checked splitting history");
    let polished = last.iteration + 1;
    say!(
        out,
        "Plot position {polished} shows polishing after {} splitting iterations.",
        last.iteration
    );
    let mut path = recorded_path(
        result.initial_point.view(),
        Some(cost(result.initial_point.view())),
        result
            .history
            .iter()
            .map(|step| (step.iteration, step.point.view(), cost(step.point.view())))
            .chain([(polished, result.point.view(), cost(result.point.view()))]),
    );
    path.feasible = path
        .points
        .column(0)
        .iter()
        .map(|&x| Some(x <= 1.))
        .collect();
    let bounds = PointBounds::new(program.bounds.lower.clone(), program.bounds.upper.clone())?;
    show_path(
        &out,
        &format!(
            "ADMM · {} splits, then polishing at {polished}",
            last.iteration
        ),
        &path,
        &bounds,
        cost,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &AdmmOptions,
    result: &ProgramResult,
) -> Result<()> {
    let Some(last) = result.history.last() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    // At zero the two quadratic regularizers add rho and sigma to curvature 2.
    let relaxed = options.relaxation * 4. / (2. + options.rho + options.sigma);
    let projected = relaxed.min(1.);
    let predicted = (relaxed - projected).abs();
    say!(
        out,
        "The first relaxation gives x = {relaxed:.5}. Projection gives {projected}. Predicted disagreement {predicted:.5}."
    );
    if (result.history[0].point[0] - relaxed).abs() > 1e-10 {
        return Err(DesignOptError::Numerical(
            "The first relaxed step differs from the split model.".into(),
        ));
    }
    let limit = options.absolute_tolerance;
    say!(out, "Both residuals must be at most {limit}.");
    for record in &result.history {
        let Some(step) = &record.admm else {
            return Err(DesignOptError::Numerical("Missing ADMM residuals.".into()));
        };
        let x = record.point[0];
        let passed =
            step.primal_residual <= step.primal_limit && step.dual_residual <= step.dual_limit;
        if !(x > 1.
            && (step.primal_residual - (x - 1.)).abs() < 1e-10
            && step.primal_limit == limit
            && step.dual_limit == limit
            && passed == (record.iteration == last.iteration))
        {
            return Err(DesignOptError::Numerical(
                "The copy must stay at 1. Only the last split design should pass both tests."
                    .into(),
            ));
        }
        say!(
            out,
            "Step {}   x = {x:.4}   primal = {:.4}   dual = {:.4}",
            record.iteration,
            step.primal_residual,
            step.dual_residual
        );
    }
    let Some(cost) = last.objective_value else {
        return Err(DesignOptError::Numerical(
            "Missing cost before polishing.".into(),
        ));
    };
    if !(cost < 1.
        && result.success
        && result.feasible == Some(true)
        && result.point[0] == 1.
        && result.upper_bound_multipliers[0] == 2.
        && result.objective_value == Some(1.)
        && result.optimality_certificate.as_ref().is_some_and(|proof| {
            proof.certified
                && proof.duality_gap == Some(0.)
                && proof.dual_lower_bound == result.objective_value
        }))
    {
        return Err(DesignOptError::Numerical(
            "Polishing must certify the minimum at x = 1.".into(),
        ));
    }
    say!(
        out,
        "The lower cost {cost:.4} requires an infeasible design."
    );
    say!(out, "Polishing sets x = 1. The cost is 1.");
    say!(out, "The lower bound is 1. The duality gap is zero.");
    if out.folder().is_some() {
        out.write_svg("decision.svg", &polishing_svg(result))?;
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

/// Show when both residuals pass and how far the design still lies outside the bound.
fn polishing_svg(result: &ProgramResult) -> SvgPlot {
    let last = result.history.last().expect("checked splitting history");
    let step = last.admm.as_ref().expect("checked ADMM diagnostics");
    let iteration = last.iteration;
    let limit = step.primal_limit;
    let ink = "#12283d";
    let gray = "#42566e";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(BLUE);
    let purple = hex(PURPLE);
    let green = hex(darker_color(GOOD_COLOR, 0.7));
    let red = hex(darker_color(BAD_COLOR, 0.7));
    let title = "ADMM polishing removes a bound violation";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="750" viewBox="0 0 1530 998">
<title>{title}</title>
<desc>Both residuals pass at step {iteration}. The cost at this infeasible point is below the feasible minimum. Polishing sets the design to its bounded copy and certifies the minimum.</desc>
<defs>
<pattern id="dual" patternUnits="userSpaceOnUse" width="14" height="14">
<rect width="14" height="14" fill="#f5eafa"/>
<path d="M-1 1L1 -1M-1 15L15 -1M13 15L15 13" stroke="{purple}" stroke-width="2"/>
</pattern>
<clipPath id="cost"><rect x="902" y="244" width="582" height="509"/></clipPath>
</defs>
<rect width="1530" height="998" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="26">
<text x="765" y="60" font-size="42">{title}</text>
<g fill="{gray}" font-size="28">
<text x="765" y="111">The alternating direction method of multipliers uses a bounded copy of <tspan font-style="italic">x</tspan>.</text>
<text x="765" y="147">Minimize <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>) = (<tspan font-style="italic">x</tspan> − 2)<tspan dy="-10" font-size="20">2</tspan><tspan dy="10"> for </tspan><tspan font-style="italic">x</tspan> at most 1 with a loose residual limit of {limit:.2}.</text>
</g>
<g font-size="31">
<text x="413" y="218">Both residuals pass at step {iteration}</text>
<text x="1193" y="218">Polishing uses the active bound <tspan font-style="italic">x</tspan> = 1</text>
</g>
<g font-size="28">
<text x="413" y="816">ADMM step</text>
<text transform="translate(63 499) rotate(-90)">Residual</text>
<text x="1193" y="816">Design <tspan font-style="italic">x</tspan></text>
<text transform="translate(841 499) rotate(-90)">Cost <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>)</text>
</g>"##
    );

    let residual_y = |value: f64| 753. - 509. * value / 0.60;
    for tick in 0..=6 {
        let value = tick as f64 / 10.;
        let y = residual_y(value);
        write!(
            svg,
            r#"<text x="110" y="{}" fill="{gray}" text-anchor="end">{value:.1}</text>"#,
            y + 8.
        )
        .unwrap();
        if (2..=5).contains(&tick) {
            let end = if tick == 5 { 460 } else { 678 };
            write!(
                svg,
                r##"<path d="M149 {y}H{end}" stroke="#ccd5de" stroke-width="1.5"/>"##
            )
            .unwrap();
        }
    }
    let spacing = 550. / result.history.len() as f64;
    let width = 0.30 * spacing;
    for (index, record) in result.history.iter().enumerate() {
        let x = 413. + spacing * (index as f64 + 0.5) - 275.;
        let residuals = record.admm.as_ref().expect("checked ADMM diagnostics");
        let primal_y = residual_y(residuals.primal_residual);
        let dual_y = residual_y(residuals.dual_residual);
        write!(svg, r##"<rect x="{}" y="{primal_y}" width="{width}" height="{}" fill="{blue}"/>
<rect x="{}" y="{dual_y}" width="{width}" height="{}" fill="url(#dual)" stroke="{purple}" stroke-width="2.5"/>
<text x="{x}" y="781" fill="{gray}">{}</text>"##,x - 0.32*spacing,753.-primal_y,x + 0.02*spacing,753.-dual_y,record.iteration).unwrap();
    }
    let limit_y = residual_y(limit);
    write!(svg, r##"<path d="M122 {limit_y}H704M509 277H551" stroke="{ink}" stroke-width="3.5" stroke-dasharray="12 6"/>
<rect x="509" y="299" width="41" height="18" fill="{blue}"/>
<rect x="509" y="331" width="41" height="18" fill="url(#dual)" stroke="{purple}" stroke-width="2.5"/>
<g text-anchor="start">
<text x="563" y="285">Limit {limit:.2}</text>
<text x="563" y="317">Primal</text>
<text x="563" y="349">Dual</text>
</g>"##).unwrap();

    // Zoom in on the bound. The curve is the quadratic with the exact endpoint slopes.
    let x = |design: f64| 902. + (design - 0.90) * 582. / 0.25;
    let y = |cost: f64| 753. - (cost - 0.70) * 509. / 0.5;
    let split = last.point[0];
    let split_cost = last.objective_value.expect("checked split cost");
    let polished = result.point[0];
    let minimum = result.objective_value.expect("checked minimum");
    let lower = result
        .optimality_certificate
        .as_ref()
        .and_then(|proof| proof.dual_lower_bound)
        .expect("checked lower bound");
    let (sx, sy) = (x(split), y(split_cost));
    let (px, py) = (x(polished), y(minimum));
    for tick in 7..=12 {
        let value = tick as f64 / 10.;
        write!(
            svg,
            r#"<text x="890" y="{}" text-anchor="end" fill="{gray}">{value:.1}</text>"#,
            y(value) + 8.
        )
        .unwrap();
    }
    for tick in 19..=23 {
        let value = tick as f64 / 20.;
        write!(
            svg,
            r#"<text x="{}" y="781" fill="{gray}">{value:.2}</text>"#,
            x(value)
        )
        .unwrap();
    }
    write!(svg,r##"<path d="M902 244H{px}V753H902Z" fill="#e1f1eb"/>
<path d="M{px} 244V753" stroke="{ink}" stroke-width="3"/>
<path d="M902 {}H{px}" stroke="{green}" stroke-width="3" stroke-dasharray="3 6"/>
<text x="1007" y="431" fill="{green}">Cost at least {lower}</text>
<text x="1018" y="717" fill="{green}">Feasible region</text>
<text x="1151" y="717" text-anchor="start">Bounded copy = 1</text>
<path clip-path="url(#cost)" d="M902 {}Q1193 {} 1484 {}" fill="none" stroke="{gray}" stroke-width="4"/>
<path d="M{sx} {sy} Q{} {} {} {}" stroke="{ink}" stroke-width="3.7" fill="none"/>
<g transform="translate({px} {py})">
<path d="M8 23L7 41L22 34Z" fill="{ink}"/>
<path d="M0 -17L17 0L0 17L-17 0Z" fill="{green}" stroke="white" stroke-width="3"/>
<path d="M-13 13L-64 64" stroke="{green}" stroke-width="1.7"/>
</g>
<g fill="{green}">
<text x="1212" y="627" fill="{ink}">Polish</text>
<text x="1018" y="541">Polished</text>
<text x="1018" y="573"><tspan font-style="italic">x</tspan> = {polished}</text>
<text x="1018" y="605">Cost {minimum}</text>
</g>
<g fill="{red}">
<path transform="translate({sx} {sy})" d="M-16 -9L-9 -16L0 -7L9 -16L16 -9L7 0L16 9L9 16L0 7L-9 16L-16 9L-7 0Z" stroke="white" stroke-width="3"/>
<path d="M{sx} 405V{}" stroke="{red}" stroke-width="1.7"/>
<text x="{sx}" y="324">Step {iteration} exceeds the bound</text>
<text x="{sx}" y="358"><tspan font-style="italic">x</tspan> = {split:.3}</text>
<text x="{sx}" y="391">Cost {split_cost:.4}</text>
</g>"##,y(lower),y(1.21),y(0.935),y(0.7225),px+59.,sy-10.,px+14.,py+35.,sy-18.).unwrap();

    write!(svg,r#"<text x="413" y="901">Primal residual {:.3} is the distance from <tspan font-style="italic">x</tspan> to its copy.</text>
<text x="413" y="935">Dual residual {:.3} measures the mismatch</text>
<text x="413" y="969">between the multiplier and the opposing cost slope.</text>
<text x="1193" y="901">The closest feasible point to 2 is 1.</text>
<text x="1193" y="935">Any cost below 1 requires <tspan font-style="italic">x</tspan> &gt; 1.</text>
<text x="1193" y="969">The copy is at the bound, so polishing sets <tspan font-style="italic">x</tspan> = 1.</text>
</g></svg>"#,step.primal_residual,step.dual_residual).unwrap();
    SvgPlot {
        svg,
        plotted: result.history.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
