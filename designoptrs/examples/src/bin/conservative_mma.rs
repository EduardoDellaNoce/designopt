//! See why the method of moving asymptotes (MMA) retries a trial design.
//!
//! Minimize `-16 x` on [0, 1] subject to `g(x) = 16 x^4 - 1 <= 0`. The objective favors
//! larger x. The constraint limits x to 0.5. At the start x = 0 the constraint slope is zero.
//! With poles at -1 and 1, the reciprocal constraint model reduces to
//! `m(x) = -1 + 2 rho x^2 / (1 - x^2)`. Increasing the curvature parameter rho makes
//! the model rise faster without changing its value or slope at the start.
//!
//! Conservative MMA requires each model to bound its original function from above
//! at the trial design. The first constraint model underestimates g. Increasing rho
//! moves the model boundary to the left. The next trial passes the check.
//! The two panels show a single outer iteration. See [`designopt_point::constrained`]
//! for the curvature update and the limits of the feasibility guarantee.
//!
//! Compare both roots in `decision.svg`. Does either coincide with the final design?
//! Run `cargo run -p designopt-examples --bin conservative_mma` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_examples::gradient_views::show_constrained;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, FONT_FAMILY, GOOD_COLOR, item_color};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    MmaGlobalization, MovingAsymptotesOptions, NonlinearConstraints,
    method_of_moving_asymptotes_with_callbacks,
};
use ndarray::{Array2, ArrayView1, array};

/// Return the original inequality residual.
fn constraint(x: f64) -> f64 {
    16.0 * x.powi(4) - 1.0
}

/// Reconstruct the model of the flat constraint at the common start.
fn model(x: f64, rho: f64) -> f64 {
    -1.0 + 2.0 * rho * x.powi(2) / (1.0 - x.powi(2))
}

/// Pair a trial coordinate with the curvature used to compute it.
struct Trial {
    x: f64,
    rho: f64,
}

/// Solve once and check that the recorded models explain the two decisions.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare the first trial and the retry of one conservative MMA iteration.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    // Analytic derivatives leave only the start and the trials in this callback.
    // The outer history alone omits the rejected trial.
    let mut observed = Vec::new();
    let mut objective = |x: ArrayView1<'_, f64>| {
        observed.push(x[0]);
        Ok(-16.0 * x[0])
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![constraint(x[0])], array![]);
    let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-16.0]);
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[64.0 * x[0].powi(3)]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let result = method_of_moving_asymptotes_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &MovingAsymptotesOptions {
            globalization: MmaGlobalization::Conservative,
            raa0: 0.8,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    explain_steps(&out, &observed, &result)?;

    show_constrained(
        &out,
        "Conservative moving asymptotes",
        &result,
        array![0.].view(),
        &bounds,
        |p| -16. * p[0],
        residuals,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    observed: &[f64],
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let step = result
        .history
        .first()
        .and_then(|record| record.moving_asymptotes.as_ref())
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;
    let Some(rho) = &step.rho else {
        return Err(DesignOptError::Numerical(
            "Missing curvature parameters.".into(),
        ));
    };
    if step.inner_iterations != 1 || rho.dim() != (2, 2) || observed.len() < 3 {
        return Err(DesignOptError::Numerical(
            "This example needs two subproblem solves.".into(),
        ));
    }
    // Column zero holds objective curvature. Column one belongs to g.
    let trials = [0, 1].map(|i| Trial {
        x: observed[i + 1],
        rho: rho[(i, 1)],
    });
    let [first, retry] = &trials;
    if !(retry.rho > first.rho
        && trials
            .iter()
            .all(|trial| model(trial.x, trial.rho).abs() <= 1e-5)
        && model(first.x, first.rho) < constraint(first.x)
        && model(retry.x, retry.rho) > constraint(retry.x)
        && retry.x == result.history[0].point[0]
        && step.feasible)
    {
        return Err(DesignOptError::Numerical(
            "The model comparisons do not support the trial decisions.".into(),
        ));
    }
    say!(
        out,
        "Minimize -16 x with 16 x^4 - 1 <= 0. The start is x = 0."
    );
    for (decision, trial) in [("Rejected", first), ("Accepted", retry)] {
        say!(
            out,
            "{decision}  x = {:.6}  rho = {:.6}  model = {:.3e}  g = {:.6}",
            trial.x,
            trial.rho,
            model(trial.x, trial.rho),
            constraint(trial.x)
        );
    }
    say!(
        out,
        "After one outer iteration the objective changed by {:.6}.",
        step.objective_change
    );
    let x = result.point[0];
    say!(
        out,
        "Final constraint residual {:.3e}. Cost minus minimum {:.3e}.",
        constraint(x),
        8. - 16. * x
    );
    if !(result.success && constraint(x) <= 1e-6 && (x - 0.5).abs() < 1e-6) {
        return Err(DesignOptError::Numerical(format!(
            "Expected x = 0.5 after the full run. {}",
            result.message
        )));
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &trial_figure(&trials))?;
    }
    say!(
        out,
        "{} after {} objective evaluations. Final design {:.7}.",
        result.status.as_str(),
        result.counts.objective,
        result.point
    );
    Ok(())
}

/// Draw the signed discrepancy at each trial on identical axes.
fn trial_figure(trials: &[Trial; 2]) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="880" height="516" viewBox="0 0 880 516">
<title>Why conservative MMA retries a step</title>
<desc>The first model underestimates the constraint at its trial. A higher curvature moves the next trial to the left.</desc>
<defs><clipPath id="frame"><rect width="374" height="300"/></clipPath></defs>
<rect width="880" height="516" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="15" fill="#142f46">
<text x="440" y="28" font-size="22">Conservative MMA increases the curvature parameter ρ and retries</text>
<text x="440" y="53" font-size="16">Minimize <tspan stroke="#142f46" stroke-width="0.35">−</tspan>16x with g(x) at or below zero. Both trials start at x = 0.</text>
<text transform="translate(22 272) rotate(-90)" font-size="17">Constraint residual</text>"##
    );
    // Local coordinates span 0 to 0.68 horizontally and −1.2 to 1.8 vertically.
    let horizontal = |x: f64| 550.0 * x;
    let vertical = |value: f64| 180.0 - 100.0 * value;
    for (i, trial) in trials.iter().enumerate() {
        let (left, decision, relation, color) = if i == 0 {
            (77, "Rejected", "below", hex(BAD_COLOR))
        } else {
            (489, "Accepted", "above", hex(GOOD_COLOR))
        };
        let actual = constraint(trial.x);
        let predicted = model(trial.x, trial.rho);
        let gap = (actual - predicted).abs();
        write!(
            svg,
            r##"<g transform="translate({left} 122)">
<text x="187" y="-37" font-size="19">{decision} at x = {:.4}</text>
<text x="187" y="-14" font-size="16">The model is {gap:.2} {relation} g at this trial.</text>
<text x="187" y="349" font-size="17">Design variable x</text>"##,
            trial.x
        )
        .unwrap();
        for tick in 0..=6 {
            let x = f64::from(tick) / 10.0;
            let at = horizontal(x);
            write!(
                svg,
                r##"<path d="M{at} 0v300" stroke="#e0e5eb"/>
<text x="{at}" y="320">{x:.1}</text>"##
            )
            .unwrap();
        }
        for tick in -2..=3 {
            let y = f64::from(tick) / 2.0;
            let at = vertical(y);
            let stroke = if tick == 0 { "#8291a3" } else { "#e0e5eb" };
            write!(svg, r#"<path d="M0 {at}h374" stroke="{stroke}"/>"#).unwrap();
            if i == 0 {
                write!(
                    svg,
                    r#"<text x="-11" y="{}" text-anchor="end">{}</text>"#,
                    at + 5.0,
                    format!("{y:.1}").replace(
                        '-',
                        r##"<tspan stroke="#142f46" stroke-width="0.5">−</tspan>"##
                    )
                )
                .unwrap();
            }
        }
        let mut original = String::new();
        let mut approximation = String::new();
        for pixel in 0..=374 {
            let x = f64::from(pixel) / 550.0;
            write!(original, "{pixel},{:.3} ", vertical(constraint(x))).unwrap();
            write!(
                approximation,
                "{pixel},{:.3} ",
                vertical(model(x, trial.rho))
            )
            .unwrap();
        }
        let x = horizontal(trial.x);
        let y = vertical(actual);
        let boundary = vertical(predicted);
        write!(
            svg,
            r##"<g clip-path="url(#frame)" stroke-width="2.7" fill="none">
<polyline points="{original}" stroke="#142f46"/>
<polyline points="{approximation}" stroke="{blue}" stroke-dasharray="9 5"/></g>
<g text-anchor="start">
<path d="M10 19h40" stroke="#142f46" stroke-width="2.7"/>
<text x="58" y="24">g(x) = 16x<tspan dy="-6" font-size="12">4</tspan><tspan dy="6"> <tspan stroke="#142f46" stroke-width="0.35">−</tspan> 1</tspan></text>
<path d="M10 43h40" stroke="{blue}" stroke-width="2.7" stroke-dasharray="9 5"/>
<circle cx="30" cy="43" r="5.5" stroke="{blue}" stroke-width="2.5" fill="white"/>
<text x="58" y="48">Model with ρ = {:.2}</text>
<circle cy="280" r="4.5"/><text x="10" y="265">Start</text></g>
<path d="M{x} {boundary}V{y}" stroke="{color}" stroke-width="4"/>
<circle cx="{x}" cy="{boundary}" r="5.5" stroke="{blue}" stroke-width="2.5" fill="white"/>
<circle cx="{x}" cy="{y}" r="6.5" fill="{color}" stroke="white" stroke-width="1.5"/>"##,
            trial.rho
        )
        .unwrap();
        let (actual_anchor, gx, gy) = if i == 0 {
            ("end", -12.0, 5.0)
        } else {
            ("start", 12.0, 20.0)
        };
        write!(
            svg,
            r#"<text text-anchor="{actual_anchor}" x="{}" y="{}">g = {}</text></g>"#,
            x + gx,
            y + gy,
            format!("{actual:.2}").replace(
                '-',
                r##"<tspan stroke="#142f46" stroke-width="0.35">−</tspan>"##
            )
        )
        .unwrap();
    }
    svg.push_str(r#"<text x="440" y="501" font-size="16">Open circles show model values near zero. To pass, the model must be at or above g at the trial.</text></g></svg>"#);
    SvgPlot {
        svg,
        plotted: trials.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
