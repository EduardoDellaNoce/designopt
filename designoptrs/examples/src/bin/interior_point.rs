//! See why two full interior-point steps stop short of an active bound.
//!
//! The cost `1 - x` falls as x increases. The bound `x <= 1` sets the minimum at x = 1.
//! The log barrier subtracts `mu * ln(1 - x)` from the cost. The resulting objective
//! grows without limit as x approaches 1 from below. Its slope `-1 + mu / (1 - x)`
//! vanishes at the barrier minimum. There the gap `1 - x` equals mu.
//!
//! The solver targets `(1 - x) * z = mu`, where z is the bound multiplier.
//! Here z starts at one and stays there because it balances the constant cost slope of -1.
//! The Newton equation becomes `1 - x - step = mu`. One full step therefore reaches
//! the exact barrier minimum. In general this takes several steps.
//!
//! The initial weight 2.5 makes the first two reductions easy to see. The solver
//! reduces the weight before each step shown. It moves from 0 to 0.5 and then to 0.9.
//! Later steps approach the bound while staying inside.
//! See [the interior-point method](designopt_point::interior_point) for the algorithm.
//!
//! Compare the first two gaps in `decision.svg`. Does the final gap also equal its weight?
//! Run `cargo run -p designopt-examples --bin interior_point` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_examples::gradient_views::show_constrained;
use designopt_point::constrained::ConstraintTolerances;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstraintResiduals,
    NonlinearConstraints,
};
use designopt_point::interior_point::{InteriorPointOptions, interior_point_with_callbacks};
use ndarray::{ArrayView1, array};

/// Check the first two full steps and the final distance to the bound.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare two interior-point steps at different barrier weights.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![f64::NEG_INFINITY], array![1.])?;
    let tolerances = ConstraintTolerances::uniform(0, 0, 1e-6)?;
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.]);
    let mut hessian =
        |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| Ok(array![[0.]]);
    let result = interior_point_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(1. - x[0]),
        array![0.].view(),
        &bounds,
        &mut constraints,
        &InteriorPointOptions {
            initial_mu: 2.5,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            lagrangian_hessian: Some(&mut hessian),
            ..Default::default()
        },
        None,
    )?;
    let final_gap = 1. - result.point[0];
    if !(result.success
        && final_gap > 0.
        && final_gap <= 1e-6
        && result.history.iter().all(|record| record.point[0] < 1.))
    {
        return Err(DesignOptError::Numerical(format!(
            "The solve must approach x = 1 from inside the bound. {}",
            result.message
        )));
    }
    explain_steps(&out, &result, final_gap)?;

    show_constrained(
        &out,
        "Primal-dual interior point",
        &result,
        array![0.].view(),
        &bounds,
        |p| 1. - p[0],
        rows,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
    final_gap: f64,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical("Expected two full steps.".into()));
    };
    let steps = [full_step(first, 0.5)?, full_step(second, 0.1)?];
    say!(out, "Minimize 1 - x with x <= 1. The start is x = 0.");
    for step in &steps {
        say!(
            out,
            "Full step {} with weight {:.2} reaches x = {:.2}. The gap is {:.2}.",
            step.iteration,
            step.mu,
            step.x,
            1. - step.x
        );
    }
    say!(out, "The final gap to x = 1 is {final_gap:.2e}.");
    if out.folder().is_some() {
        out.write_svg("decision.svg", &barrier_svg(&steps))?;
    }
    say!(
        out,
        "{} after {} objective evaluations. Final design {:.10}.",
        result.status.as_str(),
        result.counts.objective,
        result.point
    );
    Ok(())
}

struct Step {
    iteration: usize,
    mu: f64,
    x: f64,
    barrier_value: f64,
}

/// Verify that the barrier slope vanishes at the accepted design.
fn full_step(record: &ConstrainedIteration, weight: f64) -> Result<Step> {
    let Some(ConstrainedDiagnostics::InteriorPoint(step)) = record.diagnostics.as_deref() else {
        return Err(DesignOptError::Numerical(
            "Missing barrier diagnostics.".into(),
        ));
    };
    let x = record.point[0];
    let gap = 1. - x;
    if !((step.mu - weight).abs() < 1e-12
        && (step.primal_step - 1.).abs() < 1e-12
        && (record.objective_value - gap).abs() < 1e-12
        && (step.mu / gap - 1.).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "Each full step must reach its barrier minimum.".into(),
        ));
    }
    Ok(Step {
        iteration: record.iteration,
        mu: step.mu,
        x,
        barrier_value: record.objective_value - step.mu * gap.ln(),
    })
}

/// Place both accepted designs on the curves for their recorded barrier weights.
fn barrier_svg(steps: &[Step; 2]) -> SvgPlot {
    let x = |v: f64| 148. + 892. * v;
    let y = |v: f64| 583. - 329. * v;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.82));
    let purple = hex(item_color(3));
    let green = hex(darker_color(GOOD_COLOR, 0.75));
    let ink = "#12283d";
    let gray = "#40566e";
    let title = "A smaller barrier weight moves the minimum toward the bound";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="784" viewBox="0 0 1200 784">
<title>{title}</title>
<desc>The circle and diamond mark the first two accepted designs. Each minimizes its barrier objective. The star marks the original minimum at the upper bound.</desc>
<rect width="1200" height="784" fill="white"/>
<defs><clipPath id="plot"><rect x="126" y="152" width="1021" height="448"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="600" y="49" font-size="32">{title}</text>
<text x="600" y="89" fill="{gray}" font-size="22">Minimize f(x) = 1 − x for x at most 1.</text>
<text x="600" y="118" fill="{gray}" font-size="22">The solid curves show the barrier objective f(x) − μ ln(1 − x) for x &lt; 1.</text>
<rect x="1040" y="152" width="107" height="448" fill="#edf1f5"/>
<text transform="translate(1095 323) rotate(-90)" fill="{gray}">Beyond the bound at x = 1</text>
<text transform="translate(66 376) rotate(-90)" font-size="22">Objective value</text>
<text x="636" y="648" font-size="22">Design x</text>
<g fill="{gray}" font-size="20">"##
    );
    for tick in [0., 0.25, 0.5, 0.75, 0.9, 1.] {
        write!(svg, r#"<text x="{}" y="619">{tick:.2}</text>"#, x(tick)).unwrap();
    }
    for tick in [0., 0.25, 0.5, 0.75, 1., 1.25] {
        write!(
            svg,
            r##"<path d="M126 {}H1040" stroke="#d6e0e9" stroke-width="1.5"/>
<text x="120" y="{}" text-anchor="end">{tick:.2}</text>"##,
            y(tick),
            y(tick) + 7.
        )
        .unwrap();
    }
    write!(
        svg,
        r#"</g>
<path d="M1040 152V600" stroke="{ink}" stroke-width="3"/>
<path d="M148 254L1040 583" stroke="{gray}" stroke-width="3" stroke-dasharray="11 5"/>
<text x="326" y="458" fill="{gray}">Original cost 1 − x</text>
<path d="M350 439L464 375" stroke="{gray}" stroke-width="1.6"/>"#
    )
    .unwrap();
    for (step, color, label_x, label_y, leader, marker) in [
        (&steps[0], blue, 594, 207, "M594 244", r#"<circle r="10"/>"#),
        (
            &steps[1],
            purple,
            803,
            368,
            "M844 404",
            r#"<path d="M0 -13L13 0L0 13L-13 0Z"/>"#,
        ),
    ] {
        // Geometric spacing resolves the sharp rise next to the bound.
        let mut curve = String::from("M148 254");
        let mut continuation = String::new();
        for i in 1..=1200 {
            let gap = 10_f64.powf(-7. * f64::from(i) / 1200.);
            let value = gap - step.mu * gap.ln();
            write!(curve, "L{:.2} {:.2}", x(1. - gap), y(value)).unwrap();
            // Stop before the curve and the bound occupy the same pixels.
            if gap < 0.016 {
                let angle = (-329. * (step.mu / gap - 1.) / 892.).atan().to_degrees();
                write!(
                    continuation,
                    r#"<path transform="translate({} {}) rotate({angle})" d="M8 0L-11 -7V7Z"/>"#,
                    x(1. - gap),
                    y(value)
                )
                .unwrap();
                break;
            }
            if y(value) < 150. {
                break;
            }
        }
        let cx = x(step.x);
        let cy = y(step.barrier_value);
        write!(svg, r#"<g fill="{color}">
<path d="{curve}" clip-path="url(#plot)" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>
{continuation}
<path d="M{cx} 583V{cy}" stroke="{color}" stroke-width="2.4" stroke-dasharray="2 4"/>
<path d="{leader}L{cx} {cy}" stroke="{color}" stroke-width="1.8"/>
<g transform="translate({cx} {cy})" stroke="white" stroke-width="2.5">{marker}</g>
<text x="{label_x}" y="{label_y}">Step {} with μ = {:.2}<tspan x="{label_x}" dy="26">Minimum at x = {:.2}</tspan></text>
</g>"#, step.iteration, step.mu, step.x).unwrap();
    }
    write!(svg, r#"<circle cx="148" cy="254" r="8" fill="{ink}" stroke="white" stroke-width="2.5"/>
<text x="157" y="223" text-anchor="start">Start at x = 0</text>
<text x="817" y="578" font-size="20" fill="{green}">Original minimum at x = 1</text>
<path d="M954 574L1024 583" stroke="{green}" stroke-width="1.6"/>
<path transform="translate(1040 583)" d="M0 -15L4 -5L14 -5L6 2L9 13L0 7L-9 13L-6 2L-14 -5L-4 -5Z" fill="{green}" stroke="white" stroke-linejoin="round" stroke-width="2.5"/>
<text x="600" y="705" font-size="22">At each barrier minimum, the slope −1 + μ / (1 − x) is zero.</text>
<text x="600" y="736" font-size="22">The gap 1 − x equals the barrier weight μ here. It falls from {:.2} to {:.2} in the second step.</text>
</g></svg>"#, 1. - steps[0].x, 1. - steps[1].x).unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
