//! See how two slopes determine the curvature along a feasible line.
//!
//! Reduced-Hessian sequential quadratic programming (SQP) minimizes
//! `f(x, y) = x^2 / 2 + 2(y - 5)^2` subject to `y = x / 2`.
//! The solver chooses x as the independent coordinate. Every feasible step is
//! the change in x times `Z = (1, 1/2)`. The reduced Hessian `Zᵀ H Z` gives
//! the model curvature along the line per unit change in x.
//!
//! At (0, 0), the objective gradient is (0, -20). Its dot product with Z gives
//! the slope -10. The initial Hessian model H is the identity. Its reduced
//! curvature is `1 + (1/2)^2 = 1.25`. The first model predicts a minimum at
//! `x = 10 / 1.25 = 8`. Its predicted cost is 10, which is 24 below the actual
//! cost. The solver accepts (8, 4) because the cost falls from 50 to 34.
//!
//! The slope at (8, 4) is 6. The secant update matches the slope change over
//! the step. The constraint is linear, so its gradient stays constant.
//! The new reduced curvature is `(6 - (-10)) / 8 = 2`.
//! The second step reaches `x = 8 - 6 / 2 = 5`. Substitution gives
//! `f(x, x / 2) = (x - 5)^2 + 25`, which confirms the minimum.
//! See [`designopt_point::reduced_hessian_sqp`] for the algorithm.
//!
//! Use the slopes in `decision.svg` to predict the second step before reading the output.
//! Run `cargo run -p designopt-examples --bin reduced_hessian_sqp` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::constrained::ConstraintTolerances;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints,
};
use designopt_point::programming::LinearConstraints;
use designopt_point::reduced_hessian_sqp::{
    ReducedHessianSqpOptions, reduced_hessian_sqp_with_callbacks,
};
use ndarray::{ArrayView1, array};

fn cost(x: f64, y: f64) -> f64 {
    x * x / 2.0 + 2.0 * (y - 5.0).powi(2)
}

/// A quadratic model along the feasible line, centered at a recorded design.
struct Model {
    x: f64,
    value: f64,
    slope: f64,
    curvature: f64,
}

impl Model {
    fn predict(&self, x: f64) -> f64 {
        let step = x - self.x;
        self.value + step * (self.slope + self.curvature * step / 2.0)
    }

    fn minimizer(&self) -> f64 {
        self.x - self.slope / self.curvature
    }
}

/// Recover each reduced model from the gradients before the two accepted steps.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Learn the curvature along a feasible line from two slopes.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::unbounded(2)?;
    let tolerances = ConstraintTolerances::uniform(0, 1, DEFAULT_CONSTRAINT_TOLERANCE)?;
    let mut rows = LinearConstraints::empty(2);
    rows.equality_matrix = array![[1., -2.]];
    rows.equality_rhs = array![0.];
    let mut limits = NonlinearConstraints::from_linear(&mut rows, DEFAULT_CONSTRAINT_TOLERANCE)?;
    let mut gradient = |p: ArrayView1<'_, f64>| Ok(array![p[0], 4.0 * (p[1] - 5.0)]);
    let result = reduced_hessian_sqp_with_callbacks(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p[0], p[1])),
        array![0., 0.].view(),
        &bounds,
        &mut limits,
        &ReducedHessianSqpOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    )?;

    explain_steps(&out, &result)?;

    show_constrained(
        &out,
        "Reduced-Hessian sequential quadratic programming",
        &result,
        array![0., 0.].view(),
        &bounds,
        |p| cost(p[0], p[1]),
        |p| ConstraintResiduals::new(array![], array![p[0] - 2. * p[1]]),
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    let full_step = |step: &ConstrainedIteration| {
        matches!(step.diagnostics.as_deref(),
            Some(ConstrainedDiagnostics::ReducedHessianSqp(data))
                if data.basic == [1] && data.superbasic == [0] && near(data.step_length, 1.))
    };
    if !(result.success && full_step(first) && full_step(second)) {
        return Err(DesignOptError::Numerical(
            "Expected two full steps with x as the independent coordinate.".into(),
        ));
    }
    let a = first
        .linearization
        .as_ref()
        .expect("retained first gradient");
    let b = second
        .linearization
        .as_ref()
        .expect("retained second gradient");
    let z = array![1., 0.5];
    let initial = Model {
        x: a.point[0],
        value: result.initial_objective_value.expect("observed start"),
        slope: a.objective_gradient.dot(&z),
        curvature: z.dot(&z),
    };
    let slope = b.objective_gradient.dot(&z);
    let updated = Model {
        x: b.point[0],
        value: first.objective_value,
        slope,
        curvature: (slope - initial.slope) / (b.point[0] - a.point[0]),
    };
    let prediction = initial.predict(first.point[0]);
    if !(near(initial.x, 0.)
        && near(a.point[1], 0.)
        && near(initial.value, 50.)
        && near(initial.slope, -10.)
        && near(initial.curvature, 1.25)
        && near(first.point[0], initial.minimizer())
        && near(first.point[1], 4.)
        && near(updated.x, 8.)
        && near(b.point[1], 4.)
        && near(prediction, 10.)
        && near(updated.value, 34.)
        && near(updated.slope, 6.)
        && near(updated.curvature, 2.)
        && near(second.point[0], updated.minimizer())
        && near(second.point[1], 2.5)
        && near(second.objective_value, 25.)
        && near(result.point[0], 5.)
        && near(result.point[1], 2.5)
        && result.objective_value.is_some_and(|v| near(v, 25.)))
    {
        return Err(DesignOptError::Numerical(
            "The two reduced models must lead to (8, 4) and then (5, 2.5).".into(),
        ));
    }

    say!(out, "Start at (0, 0) with cost {:.0}.", initial.value);
    say!(
        out,
        "Slope {:.0} and reduced curvature {:.2} give x = {:.0}.",
        initial.slope,
        initial.curvature,
        first.point[0]
    );
    say!(
        out,
        "At ({:.0}, {:.0}), the model predicts {prediction:.0}. The actual cost is {:.0}.",
        first.point[0],
        first.point[1],
        updated.value
    );
    say!(
        out,
        "The slope is now {:.0}. The slope change per unit of x gives curvature {:.0}.",
        updated.slope,
        updated.curvature
    );
    say!(
        out,
        "Minimum at ({:.0}, {:.1}) with cost {:.0}.",
        second.point[0],
        second.point[1],
        second.objective_value
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &steps_svg(first, second, &initial, &updated),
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

/// Compare the accepted designs with the two quadratic models along the line.
fn steps_svg(
    first: &ConstrainedIteration,
    second: &ConstrainedIteration,
    initial: &Model,
    updated: &Model,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#1f5a9a";
    let purple = "#824487";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "The reduced Hessian captures curvature along the line";
    let start = &first.linearization.as_ref().expect("retained start").point;
    let trial = &first.point;
    let minimum = &second.point;
    let predicted = initial.predict(trial[0]);
    let actual = first.objective_value;
    let gap = actual - predicted;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1484" height="997" viewBox="0 0 1484 997">
<title>{title}</title>
<desc>The first step reaches (8, 4) and lowers cost from 50 to 34. The slope along the line changes from −10 to 6. The updated model reaches the minimum at (5, 2.5) with cost 25.</desc>
<defs><clipPath id="plane"><rect x="104" y="297" width="578" height="432"/></clipPath></defs>
<rect width="1484" height="997" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="22">
<text x="742" y="78" font-size="36">{title}</text>
<text x="742" y="153" fill="{gray}" font-size="24">Minimize <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>, <tspan font-style="italic">y</tspan>) = <tspan font-style="italic">x</tspan><tspan dy="-9" font-size="16">2</tspan><tspan dy="9">/2 + 2(</tspan><tspan font-style="italic">y</tspan> − 5)<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> along </tspan><tspan font-style="italic">y</tspan> = <tspan font-style="italic">x</tspan>/2.   Each unit change in <tspan font-style="italic">x</tspan> moves <tspan font-style="italic">y</tspan> by half a unit.</text>
<g font-size="29">
<text x="393" y="233">Two steps along the feasible line</text>
<text x="1132" y="233">Cost along the line</text>
</g>
<g fill="{gray}">
<text x="393" y="277">Each gray curve connects designs of equal cost.</text>
<text x="1132" y="277">At <tspan font-style="italic">x</tspan> = 8 the first model is low by {actual:.0} − {predicted:.0} = {gap:.0}.</text>
</g>
<g font-size="24" font-style="italic">
<text x="393" y="788">x</text>
<text x="1132" y="788">x</text>
<text transform="translate(65 513) rotate(-90)">y</text>
</g>
<text transform="translate(783 513) rotate(-90)" font-size="24">Cost</text>"##
    );

    let plane = |x: f64, y: f64| (142. + 54. * x, 648. - 54. * y);
    let profile = |x: f64, value: f64| (871. + 56.2 * x, 763. - 8.31 * value);
    for tick in [0., 2., 4., 5., 6., 8., 10.] {
        let tick_color = if tick == 5. { green.as_str() } else { gray };
        for x in [plane(tick, 0.).0, profile(tick, 0.).0] {
            write!(
                svg,
                r#"<text x="{x}" y="758" fill="{tick_color}">{tick}</text>"#
            )
            .unwrap();
        }
    }
    for tick in [0., 2., 4., 6.] {
        let y = plane(0., tick).1 + 7.;
        write!(svg, r#"<text x="84" y="{y}" fill="{gray}">{tick}</text>"#).unwrap();
    }
    for tick in [10., 20., 30., 40., 50.] {
        let y = profile(0., tick).1;
        write!(
            svg,
            r##"<path d="M831 {y}H1433" stroke="#d6e0e9" stroke-width="1.5"/>
<text x="818" y="{}" fill="{gray}" text-anchor="end">{tick}</text>"##,
            y + 7.
        )
        .unwrap();
    }

    // The ellipses are centered at the unconstrained minimum (0, 5).
    for level in [12_f64, 25., 34., 50.] {
        let radius = 54. * (2. * level).sqrt();
        write!(svg, r##"<ellipse clip-path="url(#plane)" cx="142" cy="378" rx="{radius}" ry="{}" fill="none" stroke="#8795a9" stroke-width="2.1"/>"##,radius/2.).unwrap();
    }
    write!(
        svg,
        r#"<path d="M104 667L682 378" stroke="{gray}" stroke-width="2.7" stroke-dasharray="10 6"/>
<text x="634" y="368" fill="{gray}"><tspan font-style="italic">y</tspan> = <tspan font-style="italic">x</tspan>/2</text>"#
    )
    .unwrap();

    // Both steps follow the feasible line. Mark the return over the last part of the first step.
    for (from, to, color, width, inset) in [
        (start, trial, blue, 10., 12.),
        (trial, minimum, green.as_str(), 3.8, 41.),
    ] {
        let (x, y) = plane(from[0], from[1]);
        let (tx, ty) = plane(to[0], to[1]);
        let length = (tx - x).hypot(ty - y);
        let angle = (ty - y).atan2(tx - x).to_degrees();
        let outline = if color == green { "white" } else { "none" };
        write!(
            svg,
            r#"<g transform="translate({x} {y}) rotate({angle})">
<path transform="translate({length} 0)" d="M-36 0H-8" stroke="{outline}" stroke-width="13"/>
<path d="M{inset} 0H{shaft}" stroke="{outline}" stroke-width="6.4" stroke-linecap="round"/>
<path d="M{inset} 0H{shaft}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>
<path transform="translate({length} 0)" d="M-13 0L-34 -10V10Z" stroke="{outline}" stroke-width="2" fill="{color}"/>
</g>"#,
            shaft = length - 31.
        )
        .unwrap();
    }
    write!(
        svg,
        r#"<text x="195" y="695">Start   (0, 0)</text>
<path d="M591 570L576 447" stroke="{blue}" stroke-width="2"/>
<text x="593" y="597" fill="{blue}">Step 1   ({:.0}, {:.0})</text>
<path d="M255 415L400 505" stroke="{green}" stroke-width="2"/>
<text x="225" y="402" fill="{green}">Step 2   ({:.0}, {:.1})</text>"#,
        trial[0], trial[1], minimum[0], minimum[1]
    )
    .unwrap();

    // The updated model coincides with the actual cost on this quadratic.
    for (model, color, width, dash) in [(initial, purple, 3.7, "14 6"), (updated, ink, 4.3, "none")]
    {
        write!(svg,r#"<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" points=""#).unwrap();
        for index in 0..=210 {
            let x = -0.5 + 0.05 * f64::from(index);
            let (px, py) = profile(x, model.predict(x));
            write!(svg, "{px:.2},{py:.2} ").unwrap();
        }
        svg.push_str("\"/>");
    }
    let (px, py) = profile(trial[0], predicted);
    let (_, ay) = profile(trial[0], actual);
    write!(
        svg,
        r#"<path d="M{px} {ay}V{py}" stroke="{gray}" stroke-width="2.5" stroke-dasharray="3 5"/>
<circle cx="{px}" cy="{py}" r="10" fill="{purple}" stroke="white" stroke-width="2.5"/>
<path d="M1032 363H1086" stroke="{ink}" stroke-width="4.3"/>
<text x="1099" y="369" text-anchor="start">Updated model = actual cost</text>
<path d="M888 659H938" stroke="{purple}" stroke-width="3.7" stroke-dasharray="14 6"/>
<text x="952" y="665" text-anchor="start" fill="{purple}">First model</text>
<rect x="890" y="328" width="96" height="30" fill="white"/>
<text x="938" y="350">Start   {:.0}</text>
<text x="1237" y="464" fill="{blue}">Actual   {actual:.0}</text>
<rect x="1067" y="502" width="158" height="30" fill="white"/>
<text x="1146" y="526" fill="{green}">Minimum   {:.0}</text>
<text x="1238" y="709" fill="{purple}">Predicted   {predicted:.0}</text>"#,
        initial.value, second.objective_value
    )
    .unwrap();

    for [(sx, sy), (tx, ty), (mx, my)] in [
        [
            plane(start[0], start[1]),
            plane(trial[0], trial[1]),
            plane(minimum[0], minimum[1]),
        ],
        [
            profile(start[0], initial.value),
            profile(trial[0], actual),
            profile(minimum[0], second.objective_value),
        ],
    ] {
        write!(
            svg,
            r#"<g stroke="white" stroke-width="2.5">
<circle cx="{sx}" cy="{sy}" r="10" fill="{ink}"/>
<rect transform="translate({tx} {ty})" x="-10" y="-10" width="20" height="20" fill="{blue}"/>
<path transform="translate({mx} {my})" d="M0 -14L14 0L0 14L-14 0Z" fill="{green}"/>
</g>"#
        )
        .unwrap();
    }
    write!(svg,r#"<g font-size="24">
<text x="393" y="840" fill="{blue}">Step 1</text>
<text x="1132" y="840" fill="{green}">Step 2</text>
<text x="393" y="874">The initial Hessian model <tspan font-style="italic">H</tspan> = <tspan font-style="italic">I</tspan> is the identity.</text>
<text x="393" y="905">Reduced curvature is 1<tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + (1/2)</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> = {:.2}.</tspan></text>
<text x="393" y="935">With slope −10, the first step gives <tspan font-style="italic">x</tspan> = 10/1.25 = {:.0}.</text>
<text x="1132" y="874">At <tspan font-style="italic">x</tspan> = 8, the slope along the line is {:.0}.</text>
<text x="1132" y="905">The slope change gives curvature (6 − (−10))/8 = {:.0}.</text>
<text x="1132" y="935">The second step gives <tspan font-style="italic">x</tspan> = 8 − 6/2 = {:.0}.</text>
</g></g></svg>"#,initial.curvature,trial[0],updated.slope,updated.curvature,minimum[0]).unwrap();

    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
