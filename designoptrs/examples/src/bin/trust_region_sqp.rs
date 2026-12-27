//! See how trust-region sequential quadratic programming (SQP) splits a trial step.
//!
//! Minimize `f(x, y) = (x - 6)^2 + y^2` subject to `y = 3`. The start (0, 0)
//! violates the equality. The normal step (0, 3) removes this violation.
//! Alone, it would raise the cost from 36 to 45. The tangential step keeps
//! y fixed and reduces the cost. The two steps are perpendicular. A trust
//! radius of 5 leaves `sqrt(5^2 - 3^2) = 4` units along the line.
//! The solver tests their sum as one trial. It accepts (4, 3) with cost 13.
//! The next trial reaches (6, 3) with cost 9. For nonlinear constraints,
//! the tangent preserves only linearized feasibility.
//! See [trust-region SQP](designopt_point::trust_region_sqp) for the method.
//!
//! In `decision.svg`, why can the tangential step exceed the radius minus the normal length?
//! Run `cargo run -p designopt-examples --bin trust_region_sqp` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_examples::gradient_views::show_constrained;
use designopt_point::constrained::ConstraintTolerances;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstraintJacobians, ConstraintResiduals,
    NonlinearConstraints,
};
use designopt_point::trust_region_sqp::{
    TrustRegionSqpDiagnostics, TrustRegionSqpOptions, trust_region_sqp_with_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Check the first trial and the constrained minimum against the right triangle.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect the normal and tangential steps of one trust-region SQP trial.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::unbounded(2)?;
    let tolerances = ConstraintTolerances::uniform(0, 1, 1e-6)?;
    let mut residuals =
        |p: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![p[1] - 3.0]);
    let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let result = trust_region_sqp_with_callbacks(
        &mut |p: ArrayView1<'_, f64>| Ok((p[0] - 6.0).powi(2) + p[1].powi(2)),
        array![0.0, 0.0].view(),
        &bounds,
        &mut constraints,
        &TrustRegionSqpOptions {
            initial_radius: 5.0,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |p: ArrayView1<'_, f64>| {
                Ok(array![2.0 * (p[0] - 6.0), 2.0 * p[1]])
            }),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: Array2::zeros((0, 2)),
                    equality: array![[0.0, 1.0]],
                })
            }),
            lagrangian_hessian: Some(
                &mut |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| {
                    Ok(array![[2.0, 0.0], [0.0, 2.0]])
                },
            ),
            ..Default::default()
        },
        None,
    )?;

    explain_steps(&out, &result)?;

    show_constrained(
        &out,
        "Trust-region sequential quadratic programming",
        &result,
        array![0., 0.].view(),
        &bounds,
        |p| (p[0] - 6.).powi(2) + p[1].powi(2),
        residuals,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let close = |v: Array1<f64>| v.iter().all(|d| d.abs() < 1e-12);
    if !(result.success
        && result.history.len() == 2
        && close(&result.point - array![6.0, 3.0])
        && result
            .objective_value
            .is_some_and(|f| (f - 9.0).abs() < 1e-12))
    {
        return Err(DesignOptError::Numerical(format!(
            "Expected the second trial to reach the minimum at (6, 3). {}",
            result.message
        )));
    }
    let first = &result.history[0];
    let Some(ConstrainedDiagnostics::TrustRegionSqp(step)) = first.diagnostics.as_deref() else {
        return Err(DesignOptError::Numerical(
            "Missing trust-region SQP diagnostics.".into(),
        ));
    };
    let start = &first
        .linearization
        .as_ref()
        .expect("retained derivatives")
        .point;
    let sum = &step.normal_step + &step.tangential_step;
    let remaining = (step.radius.powi(2) - 3_f64.powi(2)).sqrt();
    say!(
        out,
        "After moving 3 units vertically the radius allows {remaining} units horizontally."
    );
    if !(close(start - array![0.0, 0.0])
        && close(&step.scale - 1.0)
        && (step.step_fraction - 1.0).abs() < 1e-12
        && close(&step.normal_step - array![0.0, 3.0])
        && close(&step.tangential_step - array![remaining, 0.0])
        && (sum.dot(&sum).sqrt() - step.radius).abs() < 1e-12
        && step.accepted
        && close(&first.point - array![4.0, 3.0])
        && (first.objective_value - 13.0).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "Expected the first trial to form a 3-4-5 triangle and reach (4, 3).".into(),
        ));
    }
    say!(
        out,
        "Start {} has cost {:.0}.",
        coordinates(start),
        result.initial_objective_value.expect("evaluated start")
    );
    say!(
        out,
        "The normal step {} reaches the line y = 3.",
        coordinates(&step.normal_step)
    );
    say!(
        out,
        "The tangential step {} keeps y fixed.",
        coordinates(&step.tangential_step)
    );
    say!(out, "Their sum uses the full radius of {:.0}.", step.radius);
    say!(
        out,
        "The first trial {} has cost {:.0}.",
        coordinates(&first.point),
        first.objective_value
    );
    say!(
        out,
        "The next trial reaches the minimum at {} with cost {:.0}.",
        coordinates(&result.point),
        result.objective_value.expect("checked minimum")
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &trial_svg(start, step, &first.point, &result.point),
        )?;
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

/// Display checked integer coordinates without signed zeros from roundoff.
fn coordinates(p: &Array1<f64>) -> String {
    format!("({}, {})", p[0].round() as i32, p[1].round() as i32)
}

/// Draw the first trial on equal coordinate scales so its length matches the trust radius.
fn trial_svg(
    start: &Array1<f64>,
    step: &TrustRegionSqpDiagnostics,
    trial: &Array1<f64>,
    minimum: &Array1<f64>,
) -> SvgPlot {
    let scale = 61.5;
    let x = |v: f64| 210.0 + scale * v;
    let y = |v: f64| 487.0 - scale * v;
    let point = |p: &Array1<f64>| (x(p[0]), y(p[1]));
    let (sx, sy) = point(start);
    let (nx, ny) = point(&(start + &step.normal_step));
    let (tx, ty) = point(trial);
    let (mx, my) = point(minimum);
    let radius = scale * step.radius;
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#185896";
    let purple = "#813780";
    let green = "#00634c";
    let title = "Two perpendicular steps share one trust radius";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="644" viewBox="0 0 1100 644">
<title>{title}</title>
<desc>The normal step reaches y = 3. The tangential step moves right along this line. Their sum reaches the trust circle at (4, 3). The star marks the constrained minimum.</desc>
<rect width="1100" height="644" fill="white"/>
<defs><clipPath id="plot"><rect x="87" y="137" width="562" height="415"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="550" y="43" font-size="29">{title}</text>
<text x="550" y="94" fill="{gray}" font-size="21">Minimize f(x, y) = (x <tspan stroke="{gray}" stroke-width="0.65">−</tspan> 6)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + y</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> subject to y = 3.  The shaded disk has trust radius 5.</tspan></text>
<circle cx="{sx}" cy="{sy}" r="{radius}" fill="#eaf2f8" stroke="#6b849c" stroke-width="2" clip-path="url(#plot)"/>
<path d="M87 {ny}H649" stroke="{ink}" stroke-width="2.5"/>
<path d="M{nx} {ny}h18v18h-18" fill="none" stroke="{gray}" stroke-width="2"/>
<text x="160" y="279">Constraint y = 3</text>
<g fill="{gray}" font-size="17">"##
    );
    for tick in 0..=5 {
        write!(
            svg,
            r#"<text x="76" y="{}">{tick}</text>"#,
            y(tick as f64) + 6.0
        )
        .unwrap();
    }
    for tick in [0, 2, 4, 6] {
        write!(svg, r#"<text x="{}" y="571">{tick}</text>"#, x(tick as f64)).unwrap();
    }
    svg.push_str(r#"</g><text x="368" y="598">x</text><text x="52" y="350">y</text>"#);
    for ((a, b), (u, v), color) in [
        ((sx, sy), (nx, ny), blue),
        ((nx, ny), (tx, ty), purple),
        ((sx, sy), (tx, ty), green),
    ] {
        let angle = (v - b).atan2(u - a).to_degrees();
        let length = (v - b).hypot(u - a) - 20.0;
        write!(
            svg,
            r#"<g transform="translate({a} {b}) rotate({angle})">
<path d="M0 0H{}" stroke="{color}" stroke-width="4.5"/>
<path transform="translate({length} 0)" d="M0 0L-15 -6V6Z" fill="{color}"/>
</g>"#,
            length - 14.0
        )
        .unwrap();
    }
    let angle = (ty - sy).atan2(tx - sx).to_degrees();
    write!(svg, r##"<circle cx="{sx}" cy="{sy}" r="8" stroke="white" stroke-width="2"/>
<circle cx="{nx}" cy="{ny}" r="7" fill="white" stroke="{blue}" stroke-width="2.5"/>
<path transform="translate({tx} {ty})" d="M0 -11L11 0L0 11L-11 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<path transform="translate({mx} {my})" d="M0 -14L3 -4L13 -4L5 2L8 11L0 6L-8 11L-5 2L-13 -4L-3 -4Z" stroke="white" stroke-width="1.5"/>
<text x="195" y="390" text-anchor="end" fill="{blue}">Normal<tspan x="195" dy="22">3 units</tspan></text>
<text x="333" y="284" fill="{purple}">Tangent  4 units</text>
<text transform="translate(348 422) rotate({angle})" fill="{green}">Trial  5 units</text>
<text x="{sx}" y="516">Start  {}<tspan x="{sx}" dy="22">Cost 36</tspan></text>
<path d="M477 227L460 289" stroke="{green}" stroke-width="1.5"/>
<text x="483" y="163" fill="{green}">First trial<tspan x="483" dy="21">{}</tspan><tspan x="483" dy="21">Cost 13</tspan></text>
<text x="{mx}" y="349">Minimum<tspan x="{mx}" dy="21">{}</tspan><tspan x="{mx}" dy="21">Cost 9</tspan></text>
<g text-anchor="start">
<text x="718" y="170" fill="{blue}" font-size="22">1   Reach the line</text>
<text x="718" y="207">The normal step raises y from 0 to 3.<tspan x="718" dy="25">Alone, it would raise the cost to 45.</tspan></text>
<text x="718" y="311" fill="{purple}" font-size="22">2   Move along the line</text>
<text x="718" y="348">Moving right reduces cost at y = 3.<tspan x="718" dy="25">The radius leaves 4 units, since 3</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7"> + 4</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7"> = 5</tspan><tspan dy="-7" font-size="13">2</tspan><tspan dy="7">.</tspan></text>
<text x="718" y="452" fill="{green}" font-size="22">3   Test the sum</text>
<text x="718" y="489">The solver tests only the sum, at (4, 3).<tspan x="718" dy="25">The cost falls from 36 to 13. The next</tspan><tspan x="718" dy="25">trial reaches the minimum cost of 9.</tspan></text>
</g></g></svg>"##, coordinates(start), coordinates(trial), coordinates(minimum)).unwrap();
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
