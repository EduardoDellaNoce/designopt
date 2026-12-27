//! Compare a root and a stationary non-root with Powell's hybrid method.
//!
//! Both equations start at x = 0.5 with derivative one. The initial scaled
//! radius of 0.5 lets the first trial reach x = 1 for x² − 1 and x = 0 for
//! x² + 1. Only the first equation reaches zero.
//!
//! The second equation reaches its minimum residual of one. Broyden's update
//! uses the secant slope between the two observations. This slope differs
//! from the derivative at the minimum. After two rejected trials, the solver
//! checks the derivative again. The derivative of F²/2 is F′F. Here F′
//! vanishes while F stays positive. The result reports `residual_stationary`
//! with `success = false`. See [`designopt_point::powell_hybrid`] for the
//! model update and the limits of this check.
//!
//! Use `decision.svg` to identify the start, the secant and the fresh derivative.
//! Run `cargo run -p designopt-examples --bin powell_hybrid` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::powell_hybrid::{PowellHybridIteration, PowellHybridOptions, powell_hybrid};
use designopt_point::{EquationProblem, EquationResult, OptimizationStatus};
use ndarray::{ArrayView1, array};

type Run = EquationResult<PowellHybridIteration>;

/// Check the root, the stationary non-root and the evidence behind the slope change.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare a root and a stationary non-root with Powell's hybrid method.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut root_checks = Vec::new();
    let mut checks = Vec::new();
    let solve = |c: f64, checks: &mut Vec<(f64, f64)>| -> Result<Run> {
        let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2) + c]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            let slope = 2.0 * x[0];
            checks.push((x[0], slope));
            Ok(array![[slope]])
        };
        let mut problem = EquationProblem::new(
            &mut residual,
            array![0.5],
            Some(&mut jacobian),
            None,
            Default::default(),
        )?;
        let options = PowellHybridOptions {
            initial_radius: 0.5,
            ..Default::default()
        };
        powell_hybrid(&mut problem, &options, None)
    };
    let root = solve(-1.0, &mut root_checks)?;
    let stationary = solve(1.0, &mut checks)?;
    if !(root.status == OptimizationStatus::Converged
        && root.success
        && root.point[0] == 1.0
        && root.residual_norm == Some(0.0)
        && root_checks == [(0.5, 1.0)]
        && stationary.status == OptimizationStatus::ResidualStationary
        && !stationary.success
        && stationary.point[0] == 0.0
        && stationary.residual_norm == Some(1.0)
        && stationary.gradient_norm == Some(0.0)
        && checks == [(0.5, 1.0), (0.0, 0.0)]
        && stationary.counts.gradient == checks.len())
    {
        return Err(DesignOptError::Numerical(
            "Expected a root at one and a checked stationary non-root at zero.".into(),
        ));
    }
    explain_steps(&out, &checks, &root, &stationary)?;

    let path = recorded_path(
        stationary.initial_point.view(),
        stationary.initial_objective_value,
        stationary
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(
        &out,
        "Powell hybrid, stationary residual",
        &path,
        &PointBounds::unbounded(1)?,
        |x| x[0].powi(2) + 1.,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    checks: &[(f64, f64)],
    root: &EquationResult<PowellHybridIteration>,
    stationary: &EquationResult<PowellHybridIteration>,
) -> Result<()> {
    let [first, second, third] = stationary.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected one accepted trial followed by two rejections.".into(),
        ));
    };
    let secant = (first.trial_residuals[0] - first.residuals[0])
        / (first.trial_point[0] - first.starting_point[0]);
    let model_slope = second.jacobian.as_ref().expect("retained model")[[0, 0]];
    let (_, fresh_slope) = checks[1];
    if !(first.step_accepted
        && first.trial_point == stationary.point
        && !second.step_accepted
        && !third.step_accepted
        && !second.jacobian_refreshed
        && model_slope == secant
        && model_slope != fresh_slope)
    {
        return Err(DesignOptError::Numerical(
            "The trial history does not show the expected secant and two rejections.".into(),
        ));
    }

    for (result, c) in [(root, -1.0), (stationary, 1.0)] {
        let x = result.point[0];
        let value = x * x + c;
        say!(
            out,
            "Residual {value}. Derivative of F²/2 {}. Trials {}. Residual evaluations {}.",
            2.0 * x * value,
            result.n_iterations,
            result.counts.objective
        );
        say!(
            out,
            "{} at x = {}, |F| = {}, success = {}.",
            result.status.as_str(),
            result.point[0],
            result.residual_norm.expect("checked residual"),
            result.success
        );
    }
    say!(
        out,
        "The first Broyden update gives a secant slope of {model_slope} at x = 0."
    );
    say!(
        out,
        "After two rejected trials the fresh slope is {fresh_slope}. The checked |F' F| is {}.",
        stationary.gradient_norm.expect("checked stationary point")
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &comparison(root, stationary, model_slope, fresh_slope),
        )?;
    }
    Ok(())
}

/// Draw the exact parabolas. Open circles mark starts and filled circles mark returned observations.
fn comparison(root: &Run, stationary: &Run, model_slope: f64, fresh_slope: f64) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let ink = "#12283d";
    let gray = "#43566c";
    let minus = format!(r#"<tspan stroke="{gray}" stroke-width="0.65">−</tspan>"#);
    let title = "Powell hybrid distinguishes a root from a stationary non-root";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="580" viewBox="0 0 900 580">
<title>{title}</title>
<desc>Both solves start at x = 0.5. The left curve reaches zero. The right curve has a horizontal tangent at a residual of one.</desc>
<rect width="900" height="580" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="450" y="32" font-size="25">{title}</text>
<text transform="translate(24 285) rotate(-90)" font-size="20">Residual F(x)</text>"##
    );

    let y = |f: f64| 360.0 - 100.0 * f;
    for tick in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5] {
        let label = tick.to_string().replace('-', &minus);
        write!(
            svg,
            r#"<text x="71" y="{}" fill="{gray}" text-anchor="end">{label}</text>"#,
            y(tick) + 6.0
        )
        .unwrap();
    }
    for (result, origin, offset, index, heading, sign, status_y) in [
        (root, 234.0, -1.0, 0, "A root", "−", 244),
        (stationary, 660.0, 1.0, 3, "Stationary point", "+", 406),
    ] {
        let line = hex(item_color(index));
        let color = hex(darker_color(item_color(index), 0.8));
        let equal = format!(r#"<tspan stroke="{color}" stroke-width="0.65">=</tspan>"#);
        let x = |v: f64| origin + 165.0 * v;
        let (a, b) = (-0.9, 1.25);
        let center = x((a + b) / 2.0);
        let start = &result.history[0];
        let (sx, sy) = (x(start.starting_point[0]), y(start.residuals[0]));
        let final_value = result.final_residuals.as_ref().expect("checked residual")[0];
        let (fx, fy) = (x(result.point[0]), y(final_value));

        // With x linear in the Bézier parameter, x² has control values a², ab and b².
        write!(
            svg,
            r##"<text x="{center}" y="73" fill="{color}" font-size="21">{heading} of F(x) {equal} x<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> <tspan stroke="{color}" stroke-width="0.65">{sign}</tspan> 1</tspan></text>
<path d="M{} 360H{}" stroke="#8292a5" stroke-width="1.7"/>
<path d="M{} {}Q{center} {} {} {}" stroke="{line}" stroke-width="4" fill="none"/>
<text x="{center}" y="{status_y}" fill="{color}" font-size="21">{}
<tspan x="{center}" dy="29">success {equal} {}</tspan></text>
<text x="{center}" y="526" font-size="20">Variable x</text>"##,
            x(a), x(b), x(a), y(a*a + offset), y(a*b + offset), x(b), y(b*b + offset),
            result.status.as_str(), result.success
        ).unwrap();
        for tick in [-0.5, 0.0, 0.5, 1.0] {
            let label = tick.to_string().replace('-', &minus);
            write!(
                svg,
                r#"<text x="{}" y="495" fill="{gray}">{label}</text>"#,
                x(tick)
            )
            .unwrap();
        }
        if result.success {
            write!(svg, r#"<text x="378" y="338" text-anchor="end" fill="{color}" font-size="20">F({}) {equal} {final_value}</text>"#, result.point[0]).unwrap();
        } else {
            // Extend the recorded secant to the left. The fresh tangent passes through the same observation.
            let model = |v: f64| final_value + model_slope * (v - result.point[0]);
            let tangent = |v: f64| final_value + fresh_slope * (v - result.point[0]);
            write!(
                svg,
                r##"<path d="M{} {}L{sx} {sy}" stroke="{gray}" stroke-width="2.5" stroke-dasharray="8 5"/>
<path d="M{} {}L{} {}" stroke="{ink}" stroke-width="2.4"/>
<path d="M{fx} {}V357m-5 -9l5 9 5 -9 M{fx} {}l-5 9m5 -9l5 9" fill="none" stroke="{line}" stroke-width="2.3"/>
<g text-anchor="start">
<text x="509" y="327" fill="{gray}">Broyden model<tspan x="509" dy="23">Secant slope {model_slope}</tspan></text>
<text x="676" y="285">Fresh tangent<tspan x="676" dy="23">Slope {fresh_slope} at x <tspan stroke="{ink}" stroke-width="0.65">=</tspan> 0</tspan></text>
<text x="676" y="339" fill="{color}" font-size="19">F({}) {equal} {final_value} <tspan stroke="{color}" stroke-width="0.65">&gt;</tspan> tolerance</text>
</g>"##,
                x(a), y(model(a)), x(-0.75), y(tangent(-0.75)), x(0.85), y(tangent(0.85)),
                fy + 12.0, fy + 12.0, result.point[0]
            ).unwrap();
        }
        write!(
            svg,
            r#"<circle cx="{sx}" cy="{sy}" r="6.5" fill="white" stroke="{line}" stroke-width="3"/>
<circle cx="{fx}" cy="{fy}" r="9" fill="{line}" stroke="white" stroke-width="2"/>
<text x="{}" y="{}" text-anchor="start">Start</text>"#,
            sx + 15.0,
            sy + if result.success { 24.0 } else { 6.0 }
        )
        .unwrap();
    }
    svg.push_str(r#"<text x="450" y="565" font-size="19">On the right, a fresh check after two rejected trials finds zero slope.</text>
</g></svg>"#);
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
