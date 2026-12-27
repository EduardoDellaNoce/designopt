//! See how one Newton correction restores a curved constraint.
//!
//! The generalized reduced gradient (GRG) method minimizes `f = y - 1.5x + 0.5`
//! on the parabola `c = 2y - x² - x = 0`. At the origin, GRG chooses y as
//! the basic variable. It can change y to restore the constraint after moving x.
//!
//! At the origin the tangent has slope 0.5. Along this tangent, the cost changes
//! by -1.5 + 0.5 = -1 per unit increase in x. This is the reduced gradient.
//! The first step predicts (1, 0.5), where c = -1. Holding x fixed gives
//! the Newton correction `-c / (∂c/∂y) = 0.5`. It is exact because c is linear in y.
//! The accepted point (1, 1) minimizes the cost on the curve. Substitution gives
//! `f = (x - 1)² / 2`. See [`designopt_point::generalized_reduced_gradient`].
//!
//! In `decision.svg`, which coordinate moves to restore feasibility?
//! Run `cargo run -p designopt-examples --bin generalized_reduced_gradient` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_examples::gradient_views::show_constrained;
use designopt_point::constrained::ConstraintTolerances;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::FONT_FAMILY;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstraintJacobians, ConstraintResiduals,
    NonlinearConstraints,
};
use designopt_point::generalized_reduced_gradient::{
    GeneralizedReducedGradientOptions, generalized_reduced_gradient_with_callbacks,
};
use ndarray::{Array2, ArrayView1, array};

fn residual(p: ArrayView1<'_, f64>) -> f64 {
    2. * p[1] - p[0].powi(2) - p[0]
}

/// Reconstruct the tangent prediction and check the recorded Newton correction.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one Newton correction at fixed x.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::unbounded(2)?;
    let tolerances = ConstraintTolerances::uniform(0, 1, 1e-6)?;
    let cost = |p: ArrayView1<'_, f64>| p[1] - 1.5 * p[0] + 0.5;
    let mut rows = |p: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![residual(p)]);
    let mut constraints = NonlinearConstraints::new(&mut rows, tolerances.clone())?;
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.5, 1.]);
    let mut jacobian = |p: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: Array2::zeros((0, 2)),
            equality: array![[-2. * p[0] - 1., 2.]],
        })
    };
    let result = generalized_reduced_gradient_with_callbacks(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        array![0., 0.].view(),
        &bounds,
        &mut constraints,
        &GeneralizedReducedGradientOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    explain_steps(&out, &result)?;

    show_constrained(
        &out,
        "Generalized reduced gradient",
        &result,
        array![0., 0.].view(),
        &bounds,
        cost,
        rows,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let Some(first) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    if !(result.success
        && near(result.point[0], 1.)
        && near(result.point[1], 1.)
        && result.initial_objective_value.is_some_and(|v| near(v, 0.5))
        && result.objective_value.is_some_and(|v| near(v, 0.)))
    {
        return Err(DesignOptError::Numerical(
            "The solver must reach the minimum at (1, 1).".into(),
        ));
    }
    let (Some(model), Some(ConstrainedDiagnostics::GeneralizedReducedGradient(step))) =
        (&first.linearization, first.diagnostics.as_deref())
    else {
        return Err(DesignOptError::Numerical(
            "The lesson needs the first linearization and step diagnostics.".into(),
        ));
    };

    let start = model.point.view();
    let cx = model.equality_jacobian[[0, 0]];
    let cy = model.equality_jacobian[[0, 1]];
    if !(step.basic == [1]
        && step.superbasic == [0]
        && near(start[0], 0.)
        && near(start[1], 0.)
        && near(cx, -1.)
        && near(cy, 2.))
    {
        return Err(DesignOptError::Numerical(
            "The first step must use x as the independent variable at (0, 0).".into(),
        ));
    }

    // The tangent satisfies c_x dx + c_y dy = 0. The first inverse Hessian is one.
    let tangent = array![1., -cx / cy];
    let reduced = model.objective_gradient.dot(&tangent);
    let prediction = &start - &(step.step_length * reduced * &tangent);
    let c = residual(prediction.view());
    let correction = &first.point - &prediction;
    if !(near(reduced, -1.)
        && step
            .reduced_gradient_norm
            .is_some_and(|v| near(v, reduced.abs()))
        && near(prediction[0], 1.)
        && near(prediction[1], 0.5)
        && near(c, -1.)
        && step.newton_iterations == 1
        && step.basis_changes == 0
        && near(correction[0], 0.)
        && near(correction[1], -c / cy)
        && near(first.constraints.equality[0], 0.)
        && near(first.objective_value, 0.))
    {
        return Err(DesignOptError::Numerical(
            "One Newton correction must restore feasibility at fixed x = 1.".into(),
        ));
    }

    say!(
        out,
        "At (0, 0) the reduced gradient is {reduced:.0} along the tangent y = {:.1}x.",
        tangent[1]
    );
    say!(
        out,
        "The tangent predicts {prediction}, with residual {c:.0}."
    );
    say!(
        out,
        "One Newton correction {correction} restores the equation."
    );
    say!(
        out,
        "The minimum at {} has cost {:.0}.",
        result.point,
        first.objective_value
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &step_svg(start, prediction.view(), first.point.view()),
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

/// Show the tangent prediction and the Newton correction on the same axes.
fn step_svg(
    start: ArrayView1<'_, f64>,
    prediction: ArrayView1<'_, f64>,
    accepted: ArrayView1<'_, f64>,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#405570";
    let blue = "#185da1";
    let purple = "#80388b";
    let green = "#106a50";
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let y = r#"<tspan font-style="italic">y</tspan>"#;
    let c = r#"<tspan font-style="italic">c</tspan>"#;
    let f = r#"<tspan font-style="italic">f</tspan>"#;
    let title = "One Newton correction restores the curved constraint";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="720" viewBox="0 0 1200 720">
<title>{title}</title>
<desc>The tangent from (0, 0) predicts (1, 0.5). At fixed x = 1, increasing y by 0.5 reaches the feasible minimum at (1, 1).</desc>
<rect width="1200" height="720" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="600" y="50" font-size="31">{title}</text>
<text x="600" y="106" fill="{gray}" font-size="21">The generalized reduced gradient method minimizes {f} = {y} − 1.5{x} + 0.5 subject to {c} = 2{y} − {x}<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> − </tspan>{x} = 0.</text>
<text x="359" y="670" font-style="italic" font-size="22">x</text>
<text x="54" y="403" font-style="italic" font-size="22">y</text>"##
    );

    // Equal axis scales preserve the tangent slope and the length of the correction.
    let map = |x: f64, y: f64| (164. + 300. * x, 568. - 300. * y);
    for tick in [0., 0.5, 1.] {
        let (tx, ty) = map(tick, tick);
        write!(svg, r##"<path d="M104 {ty}H614M{tx} 172V622" stroke="#dce4ec" stroke-width="1.4"/>
<g fill="{gray}"><text x="{tx}" y="642">{tick:.1}</text><text x="96" y="{}" text-anchor="end">{tick:.1}</text></g>"##, ty + 6.).unwrap();
    }
    // A quadratic Bézier curve traces y = (x² + x)/2 exactly from x = -0.2 to 1.2.
    // The two endpoint tangents intersect at the control point (0.5, 0.13).
    let (left, bottom) = map(-0.2, -0.08);
    let (control_x, control_y) = map(0.5, 0.13);
    let (right, top) = map(1.2, 1.32);
    write!(svg, r#"<path d="M{left} {bottom}Q{control_x} {control_y} {right} {top}" stroke="{green}" stroke-width="4" fill="none"/>
<g fill="{green}">
<text x="234" y="361">Feasible curve</text>
<text x="234" y="386">{c} = 0</text>
<path d="M273 396L327 433" stroke="{green}" stroke-width="1.5"/>
</g>"#).unwrap();

    let (sx, sy) = map(start[0], start[1]);
    let (px, py) = map(prediction[0], prediction[1]);
    let (ax, ay) = map(accepted[0], accepted[1]);
    for (from_x, from_y, to_x, to_y, color) in [(sx, sy, px, py, blue), (px, py, ax, ay, purple)] {
        let length = (to_x - from_x).hypot(to_y - from_y);
        let angle = (to_y - from_y).atan2(to_x - from_x).to_degrees();
        write!(
            svg,
            r#"<g transform="translate({from_x} {from_y}) rotate({angle})">
<path d="M9 0H{}" stroke="{color}" stroke-width="4"/>
<path transform="translate({length} 0)" d="M-15 0L-29 -7V7Z" fill="{color}"/>
</g>"#,
            length - 27.
        )
        .unwrap();
    }
    let dy = accepted[1] - prediction[1];
    let slope = (py - sy).atan2(px - sx).to_degrees();
    write!(svg,r#"<circle cx="{sx}" cy="{sy}" r="8" stroke="white" stroke-width="2"/>
<circle cx="{px}" cy="{py}" r="8" fill="white" stroke="{blue}" stroke-width="3.5"/>
<path transform="translate({ax} {ay})" d="M0 -12L12 0L0 12L-12 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<text x="164" y="530">Start (0, 0)</text>
<text transform="translate(322 526) rotate({slope})" fill="{blue}">Tangent step</text>
<text x="478" y="348" fill="{purple}" text-anchor="start">Δ{y} = +{dy:.1}</text>
<g fill="{blue}" text-anchor="start">
<text x="478" y="475">Prediction</text>
<text x="478" y="499">(1, 0.5)</text>
</g>
<text x="437" y="247" fill="{green}" text-anchor="end">Accepted (1, 1)</text>

<g text-anchor="start" transform="translate(710 0)">
<text y="205" font-size="22" fill="{blue}">1 Increase {x} along the tangent</text>
<text y="247">At (0, 0), 2d{y} − d{x} = 0, so d{y}/d{x} = 0.5.</text>
<text y="274">The reduced gradient is −1.5 + 0.5 = −1.</text>
<text y="301">The initial model curvature is 1, so Δ{x} = 1.</text>

<text y="372" font-size="22" fill="{purple}">2 Correct the basic variable {y} at {x} = 1</text>
<text y="414">The prediction gives a residual of {c} = −1.</text>
<text y="441">Each unit of {y} adds 2 to {c}, so Δ{y} = −{c}/2 = 0.5.</text>
<text y="468">One correction suffices because {c} is linear in {y}.</text>

<text y="539" font-size="22" fill="{green}">3 Check the restored point</text>
<text y="581">At (1, 1) the residual is zero. The cost falls</text>
<text y="608">from 0.5 to 0. This is the minimum because</text>
<text y="635">on the curve {f} = ({x} − 1)<tspan dy="-8" font-size="14">2</tspan><tspan dy="8">/2.</tspan></text>
</g></g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
