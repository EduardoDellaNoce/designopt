//! See which curvature NEWUOA keeps when a sample leaves the model.
//!
//! Powell's NEWUOA method performs unconstrained optimization without derivatives.
//! The cost is `2(x - 1)^2 + (y - 1)^2`. The first five samples include
//! three costs along y = 0. They determine the second derivative in x.
//!
//! After one step, every current sample has x = 0 or x = 1. Adding any
//! multiple of x^2 - x to the model leaves all five costs unchanged.
//! This changes only one Hessian entry, the second derivative in x.
//! NEWUOA minimizes the change in the Hessian, so it keeps the earlier
//! value of 4. A fresh fit minimizes the change from a zero Hessian.
//! It sets that entry to zero. See [`designopt_point::newuoa`].
//!
//! The view in decision.svg compares the models at the removed point. Here the original
//! model was exact. Retaining curvature need not improve every prediction.
//!
//! Compare both predictions at the removed point in decision.svg. Where do they still agree?
//! Run `cargo run -p designopt-examples --bin newuoa` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::PointBounds;
use designopt_point::newuoa::{NewuoaIteration, NewuoaOptions, newuoa};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use ndarray::{ArrayView1, array};

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    2.0 * (p[0] - 1.0).powi(2) + (p[1] - 1.0).powi(2)
}

/// Check the first replacement and compare both fits to the resulting samples.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Compare two quadratic fits to the same five NEWUOA samples.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let mut problem = PointProblem::new(
        &mut cost,
        PointBounds::unbounded(2)?,
        array![0.0, 0.0].view(),
    );
    let options = NewuoaOptions {
        retain_model: true,
        ..Default::default()
    };
    let result = newuoa(&mut problem, &options, None)?;
    explain_steps(&out, &result)?;

    show_path(
        &out,
        "NEWUOA",
        &result.trajectory(),
        &problem.bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::interpolation::InterpolationResult<NewuoaIteration>,
) -> Result<()> {
    let [first, second, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    if !(result.success && result.point.iter().all(|&x| near(x, 1.0))) {
        return Err(DesignOptError::Numerical(
            "The solve must reach the minimum at (1, 1).".into(),
        ));
    }
    let Some(index) = first.replaced_index else {
        return Err(DesignOptError::Numerical(
            "The first step must replace one sample.".into(),
        ));
    };
    let original = first
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let removed = original.row(index);
    let observed = first.interpolation_values.as_ref().expect("retained costs")[index];
    let points = second
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let values = second
        .interpolation_values
        .as_ref()
        .expect("retained costs");
    let curvature = second.model_hessian.as_ref().expect("retained Hessian")[[0, 0]];
    if !(near(removed[0], -1.0)
        && near(removed[1], 0.0)
        && near(points[[index, 0]], 1.0)
        && near(points[[index, 1]], 1.0)
        && near(
            first.model_hessian.as_ref().expect("retained Hessian")[[0, 0]],
            4.0,
        )
        && near(curvature, 4.0))
    {
        return Err(DesignOptError::Numerical(
            "The first step must replace (−1, 0) with (1, 1) and preserve the curvature in x."
                .into(),
        ));
    }

    // Only the coefficient of x² is free once we adjust the linear term in x.
    // The five remaining terms 1, x, y, xy and y² are independent on this set.
    for [x, y] in [[0., -1.], [0., 0.], [0., 1.], [1., 0.], [1., 1.]] {
        if !points
            .rows()
            .into_iter()
            .any(|p| near(p[0], x) && near(p[1], y))
        {
            return Err(DesignOptError::Numerical(
                "The model needs the illustrated five samples.".into(),
            ));
        }
    }
    for (point, &value) in points.rows().into_iter().zip(values) {
        let (retained, fresh) = predictions(second, point[0], point[1]);
        if !(near(retained, value) && near(fresh, value)) {
            return Err(DesignOptError::Numerical(
                "Both fits must match every current sample.".into(),
            ));
        }
    }
    let (retained, fresh) = predictions(second, removed[0], removed[1]);
    if !(near(observed, 9.0) && near(retained, observed) && near(fresh, 5.0)) {
        return Err(DesignOptError::Numerical(
            "The two fits must predict 9 and 5 at the removed design.".into(),
        ));
    }

    say!(
        out,
        "Minimum at ({:.2}, {:.2}), cost {:.3}.",
        result.point[0],
        result.point[1],
        result.objective_value.expect("observed minimum")
    );
    say!(out, "Curvature in x after replacement: {curvature:.2}.");
    say!(
        out,
        "At the removed design ({:.0}, {:.0}), the observed cost was {observed:.2}.",
        removed[0],
        removed[1]
    );
    say!(
        out,
        "NEWUOA predicts {retained:.2}. The fresh fit predicts {fresh:.2}."
    );
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &comparison_svg(second, removed[0], observed),
        )?;
    }
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    if out.diagnostics() {
        for step in &result.history {
            say!(
                out,
                "Iteration {}   design {}   cost {:.6e}",
                step.iteration,
                step.point,
                step.objective_value
            );
        }
    }
    Ok(())
}

/// Compare the recorded model with a fit that starts from zero curvature.
fn predictions(record: &NewuoaIteration, x: f64, y: f64) -> (f64, f64) {
    let values = record
        .interpolation_values
        .as_ref()
        .expect("retained costs");
    let center_cost = values.iter().copied().fold(f64::INFINITY, f64::min);
    let gradient = record.model_gradient.as_ref().expect("retained gradient");
    let hessian = record.model_hessian.as_ref().expect("retained Hessian");
    let step = array![x, y] - &record.model_center;
    let retained = center_cost + step.dot(&(gradient + 0.5 * hessian.dot(&step)));
    // Setting q_xx to zero gives the smallest Hessian norm. Compensate with
    // the linear term because x² = x at every current sample.
    let fresh = retained - 0.5 * hessian[[0, 0]] * (x * x - x);
    (retained, fresh)
}

/// Link the observed costs to the two model predictions on the same horizontal line.
fn comparison_svg(record: &NewuoaIteration, removed_x: f64, observed: f64) -> SvgPlot {
    let points = record
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let values = record
        .interpolation_values
        .as_ref()
        .expect("retained costs");
    let ink = "#12283d";
    let gray = "#465a70";
    let blue = "#205d94";
    let purple = "#922965";
    let title = "NEWUOA keeps curvature from the previous fit";
    let qxx = r#"<tspan font-style="italic">q<tspan dy="4" font-size="15">xx</tspan></tspan>"#;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="710" viewBox="0 0 1180 710">
<title>{title}</title>
<desc>Both quadratic models fit all five current observations. The curves show their predictions along y = 0. At the removed point the recorded model predicts the original cost of 9. A fresh fit predicts 5.</desc>
<rect width="1180" height="710" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="590" y="42" font-size="30">{title}</text>
<text x="590" y="83" fill="{gray}">Two quadratic models fit the same five samples but predict different costs at the removed design.</text>
<g font-size="23">
<text x="295" y="131">Observed cost at each design</text>
<text x="890" y="131">Predictions on the shaded row at <tspan font-style="italic">y</tspan> = 0</text>
<text x="295" y="545" font-style="italic">x</text>
<text x="890" y="545" font-style="italic">x</text>
<text x="43" y="328" font-style="italic">y</text>
<text transform="translate(592 322) rotate(-90)">Cost</text>
</g>
<rect x="91" y="309" width="408" height="26" fill="#e2edf7"/>
<g fill="{gray}" stroke="#dce3ea" stroke-width="1.2">"##
    );
    let left = |x: f64| 295.0 + 136.0 * x;
    let height = |y: f64| 322.0 - 129.0 * y;
    let right = |x: f64| 863.0 + 185.0 * x;
    let cost = |value: f64| 491.0 - 34.0 * value;
    for (tick, label) in [(-1., "−1"), (0., "0"), (1., "1")] {
        let (a, b, c) = (left(tick), height(tick), right(tick));
        write!(
            svg,
            r#"<path d="M{a} 150V496 M91 {b}H499 M{c} 150V496"/>
<g stroke="none">
<text x="{a}" y="518">{label}</text>
<text x="78" y="{}" text-anchor="end">{label}</text>
<text x="{c}" y="518">{label}</text>
</g>"#,
            b + 6.
        )
        .unwrap();
    }
    for tick in [1., 3., 5., 7., 9.] {
        let y = cost(tick);
        write!(
            svg,
            r#"<path d="M636 {y}H1141"/>
<text x="625" y="{}" text-anchor="end" stroke="none">{tick}</text>"#,
            y + 6.
        )
        .unwrap();
    }
    svg.push_str("</g>");

    // Each line follows the predictions of the corresponding model, including
    // the extrapolation back to the sample removed in the first step.
    let mut curve = String::new();
    let mut line = String::new();
    for i in 0..=300 {
        let x = removed_x + (1.375 - removed_x) * f64::from(i) / 300.0;
        let (q, fresh) = predictions(record, x, 0.);
        write!(curve, "{:.2},{:.2} ", right(x), cost(q)).unwrap();
        write!(line, "{:.2},{:.2} ", right(x), cost(fresh)).unwrap();
    }
    let (q, fresh) = predictions(record, removed_x, 0.);
    write!(svg, r#"<polyline points="{curve}" fill="none" stroke="{blue}" stroke-width="4"/>
<polyline points="{line}" fill="none" stroke="{purple}" stroke-width="3.6" stroke-dasharray="13 6"/>
<path transform="translate({} {})" d="M0 -8L8 7H-8Z" fill="white" stroke="{purple}" stroke-width="2.8"/>"#,
        right(removed_x),cost(fresh)).unwrap();

    for (point, &value) in points.rows().into_iter().zip(values) {
        let (x, y) = (left(point[0]), height(point[1]));
        let label = if point[0] > 0.5 && point[1] > 0.5 {
            write!(
                svg,
                r#"<rect x="{}" y="{}" width="14" height="14" stroke="white" stroke-width="1.8"/>"#,
                x - 7.,
                y - 7.
            )
            .unwrap();
            format!("New cost {value:.0}")
        } else {
            write!(
                svg,
                r#"<circle cx="{x}" cy="{y}" r="8" stroke="white" stroke-width="1.8"/>"#
            )
            .unwrap();
            format!("{value:.0}")
        };
        let on_line = point[1].abs() < 1e-10;
        let label_y = if on_line { y - 20. } else { y - 15. };
        write!(
            svg,
            r#"<rect x="{}" y="{}" width="8" height="22" fill="white"/>
<text x="{x}" y="{label_y}">{label}</text>"#,
            x - 4.,
            label_y - 17.
        )
        .unwrap();
        if on_line {
            write!(
                svg,
                r#"<circle cx="{}" cy="{}" r="8" stroke="white" stroke-width="1.8"/>"#,
                right(point[0]),
                cost(value)
            )
            .unwrap();
        }
    }
    for (x, y) in [(left(removed_x), height(0.)), (right(removed_x), cost(q))] {
        write!(svg,r#"<path transform="translate({x} {y})" d="M0 -10L10 0L0 10L-10 0Z" fill="white" stroke="{blue}" stroke-width="2.8"/>"#).unwrap();
    }
    write!(svg,r#"<rect x="155" y="285" width="8" height="22" fill="white"/>
<text x="159" y="302" fill="{blue}">Removed cost {observed:.0}</text>
<g text-anchor="start" font-size="21">
<rect x="859" y="157" width="8" height="22" fill="white"/>
<text x="698" y="174" fill="{blue}">Observed {observed:.0}, predicted {q:.0}</text>
<path d="M678 337V411H684" fill="none" stroke="{purple}" stroke-width="1.5"/>
<text x="690" y="419" fill="{purple}">Fresh fit gives {fresh:.0}</text>
</g>
<g text-anchor="start" font-size="22">
<rect x="776" y="194" width="250" height="56" fill="white"/>
<path d="M778 222H710" stroke="{blue}" stroke-width="1.5"/>
<text x="786" y="212" fill="{blue}">NEWUOA keeps {qxx}<tspan dy="-4"> = 4</tspan></text>
<text x="786" y="241" fill="{blue}">2(<tspan font-style="italic">x</tspan> − 1)<tspan dy="-8" font-size="16">2</tspan><tspan dy="8"> + 1</tspan></text>
<rect x="874" y="254" width="214" height="29" fill="white"/>
<rect x="874" y="283" width="80" height="30" fill="white"/>
<path d="M913 314V401" stroke="{purple}" stroke-width="1.5"/>
<text x="881" y="276" fill="{purple}">Fresh fit sets {qxx}<tspan dy="-4"> = 0</tspan></text>
<text x="881" y="305" fill="{purple}">3 − 2<tspan font-style="italic">x</tspan></text>
</g>
<text x="590" y="591">Along <tspan font-style="italic">y</tspan> = 0, the original costs give the model <tspan font-style="italic">q</tspan> a curvature {qxx}<tspan dy="-4"> = 9 − 2(3) + 1 = 4.</tspan></text>
<text x="590" y="632">Step 1 replaces (−1, 0) with (1, 1). Now <tspan font-style="italic">x</tspan><tspan dy="-7" font-size="15">2</tspan><tspan dy="7"> = </tspan><tspan font-style="italic">x</tspan> at all five samples, so they cannot determine {qxx}<tspan dx="3" dy="-4">.</tspan></text>
<text x="590" y="673">Both fits minimize curvature change. The fresh fit starts from zero and NEWUOA from its previous curvature.</text>
</g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: points.nrows() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
