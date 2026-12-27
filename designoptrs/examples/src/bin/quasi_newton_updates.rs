//! See what one step tells two quasi-Newton methods about curvature.
//!
//! The Davidon-Fletcher-Powell (DFP) and Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates
//! start with the identity as their inverse Hessian estimate H. For the quadratic
//! `f(x) = (x1 - x2)^2 / 3 + x2^2 / 2`, the step s = (1, 1) changes the gradient by y = (0, 1).
//! Both estimates satisfy the secant equation `H y = s`. This fixes the second column of H.
//! Symmetry fixes the lower-left entry. The upper-left entry remains free.
//!
//! The left panel shows the model contours `d^T H^-1 d = 1` in step coordinates d.
//! Both updated contours pass through s because `s^T y = 1`. Their normal there is parallel to y.
//! The right panel asks which step changes the gradient by z = (1, 0). The predictions
//! `H z` read the first column. The exact step lies halfway between them for this quadratic.
//!
//! Run `cargo run -p designopt-examples --bin quasi_newton_updates` from `designoptrs`.
//! The run saves `quasi_newton_updates.svg` and opens the figure index. Use `--no-show` to
//! suppress the window or `--no-save` to print and check the predictions without saving.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, NEUTRAL_COLOR, item_color};
use designopt_point::bunch_kaufman;
use designopt_point::differentiation::{
    InverseUpdateForm, bfgs_inverse_update, dfp_inverse_update,
};
use ndarray::{Array1, Array2, array};

/// Match each inverse Hessian to its response to the observed and orthogonal gradient changes.
struct Model {
    name: &'static str,
    inverse: Array2<f64>,
    observed: Array1<f64>,
    predicted: Array1<f64>,
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare two inverse Hessian updates after the same observed step.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let hessian = array![[2. / 3., -2. / 3.], [-2. / 3., 5. / 3.]];
    let step = array![1., 1.];
    let change = hessian.dot(&step);
    let probe = array![1., 0.];
    let exact = bunch_kaufman(hessian.view())?.solve(probe.view())?;

    let initial = Array2::eye(2);
    let (dfp, dfp_applied) = dfp_inverse_update(
        &initial,
        step.view(),
        change.view(),
        1e-12,
        InverseUpdateForm::Product,
    )?;
    let (bfgs, bfgs_applied) = bfgs_inverse_update(&initial, step.view(), change.view(), 1e-12)?;
    let models =
        [("Initial", initial), ("DFP", dfp), ("BFGS", bfgs)].map(|(name, inverse)| Model {
            name,
            observed: inverse.dot(&change),
            predicted: inverse.dot(&probe),
            inverse,
        });

    say!(
        out,
        "The step s = {} changes the gradient by y = {}.",
        pair(&step),
        pair(&change)
    );
    say!(
        out,
        "Which step would change the gradient by z = {}?",
        pair(&probe)
    );
    for model in &models {
        say!(
            out,
            "{:7}  H y = {}    H z = {}",
            model.name,
            pair(&model.observed),
            pair(&model.predicted)
        );
    }
    say!(
        out,
        "The exact step for this quadratic is {}.",
        pair(&exact)
    );

    let [_, dfp, bfgs] = &models;
    if !dfp_applied || !bfgs_applied || dfp.observed != step || bfgs.observed != step {
        return Err(DesignOptError::Numerical(
            "Both updates must reproduce the observed step.".into(),
        ));
    }
    let midpoint = (&dfp.predicted + &bfgs.predicted) * 0.5;
    if dfp.predicted == bfgs.predicted || (&midpoint - &exact).iter().any(|e| e.abs() > 1e-14) {
        return Err(DesignOptError::Numerical(
            "The exact step must bisect the two distinct predictions.".into(),
        ));
    }
    if out.folder().is_some() {
        out.write_svg(
            "quasi_newton_updates.svg",
            &comparison(&models, &change, &probe, &exact)?,
        )?;
    }
    out.finish()
}

/// Format the integer and half-integer coordinates of this lesson.
fn pair(point: &Array1<f64>) -> String {
    let coordinate = |value: f64| format!("{value:.1}").trim_end_matches(".0").to_owned();
    format!("({}, {})", coordinate(point[0]), coordinate(point[1]))
}

/// Pixels per unit in both directions in both panels.
const SCALE: f64 = 85.;

/// Draw a grid with integer ticks relative to its upper left corner.
fn grid(svg: &mut String, origin: [f64; 2], first_x: i32, first_y: i32) {
    let [ox, oy] = origin;
    let label = |i: i32| {
        i.to_string().replace(
            '-',
            r##"<tspan stroke="#12283d" stroke-width="0.5">−</tspan>"##,
        )
    };
    let color = |tick| if tick == 0 { "#a6b1c0" } else { "#e0e5eb" };
    for tick in first_x..=first_x + 4 {
        let x = ox + f64::from(tick) * SCALE;
        if x <= 340. {
            write!(
                svg,
                r#"<path d="M{x} 0v238" stroke="{}"/><text x="{x}" y="257">{}</text>"#,
                color(tick),
                label(tick)
            )
            .unwrap();
        }
    }
    for tick in first_y..=first_y + 2 {
        let y = oy - f64::from(tick) * SCALE;
        write!(
            svg,
            r#"<path d="M0 {y}h340" stroke="{}"/><text x="-9" y="{}" text-anchor="end">{}</text>"#,
            color(tick),
            y + 5.,
            label(tick)
        )
        .unwrap();
    }
    svg.push_str(r#"<text x="170" y="280" font-size="15">Step component d<tspan dy="3" font-size="12">1</tspan></text>
<text transform="translate(-36 119) rotate(-90)" font-size="15">Step component d<tspan dy="3" font-size="12">2</tspan></text>"#);
}

/// Intersect each ray u with the contour by solving for its radius in the quadratic form.
fn contour(inverse: &Array2<f64>) -> Result<String> {
    let curvature = bunch_kaufman(inverse.view())?.solve_matrix(Array2::eye(2).view())?;
    let mut points = String::new();
    for degrees in 0..=360 {
        let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
        let unit = array![cos, sin];
        let radius = SCALE / unit.dot(&curvature.dot(&unit)).sqrt();
        write!(points, "{:.2},{:.2} ", radius * cos, -radius * sin).unwrap();
    }
    Ok(points)
}

/// Draw the shared secant point and the different predictions on a common scale.
fn comparison(
    models: &[Model; 3],
    change: &Array1<f64>,
    probe: &Array1<f64>,
    exact: &Array1<f64>,
) -> Result<SvgPlot> {
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="832" height="438" viewBox="0 0 832 438">
<title>One observed step, two inverse Hessian estimates</title>
<desc>Both updated contours touch at the observed step. For an orthogonal gradient change the two estimates predict different steps.</desc>
<rect width="832" height="438" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14" fill="#12283d">
<text x="416" y="26" font-size="19">One observed step s, one gradient change y, two inverse Hessian estimates H</text>
<g transform="translate(56 99)">
<text x="170" y="-40" font-size="16">Both updates reproduce s for y = {}</text>
<text x="170" y="-18" fill="#354861">Model contours d<tspan dy="-5" font-size="12">T</tspan><tspan dy="5"> H</tspan><tspan dy="-5" font-size="12">-1</tspan><tspan dy="5"> d = 1</tspan></text>"##,
        pair(change)
    );
    let colors = [NEUTRAL_COLOR, item_color(0), item_color(3)]
        .map(|[r, g, b]| format!("#{r:02x}{g:02x}{b:02x}"));
    grid(&mut svg, [170., 119.], -2, -1);
    for (i, model) in models.iter().enumerate() {
        let color = &colors[i];
        let dash = ["8 5", "none", "11 4 2 4"][i];
        let key = 16 + 114 * i;
        write!(
            svg,
            r#"<g fill="none" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash}">
<polyline transform="translate(170 119)" points="{}"/><path d="M{key} 309h34"/></g>
<text x="{}" y="314" text-anchor="start">{}</text>"#,
            contour(&model.inverse)?,
            key + 42,
            model.name
        )
        .unwrap();
    }
    for (model, label, offset) in [
        (&models[0], "Initial H y", -62.),
        (&models[1], "H y = s", 0.),
    ] {
        let x = 170. + SCALE * model.observed[0];
        let y = 119. - SCALE * model.observed[1];
        write!(
            svg,
            r#"<circle cx="{x}" cy="{y}" r="4.3"/>
<rect x="{}" y="{}" width="116" height="19" fill="white"/>
<text x="{}" y="{}">{label} = {}</text>"#,
            x + offset - 58.,
            y - 25.,
            x + offset,
            y - 12.,
            pair(&model.observed)
        )
        .unwrap();
    }
    write!(
        svg,
        r##"</g><g transform="translate(472 99)">
<text x="170" y="-40" font-size="16">Predictions differ for z = {}, orthogonal to y</text>
<text x="170" y="-18" fill="#354861">Predicted steps d = H z</text>"##,
        pair(probe)
    )
    .unwrap();
    grid(&mut svg, [34., 170.], 0, 0);
    for (i, model) in models.iter().enumerate() {
        let color = &colors[i];
        let dx = SCALE * model.predicted[0];
        let dy = -SCALE * model.predicted[1];
        let angle = dy.atan2(dx).to_degrees();
        let length = dx.hypot(dy);
        let x = 34. + dx;
        let y = 170. + dy + if i == 0 { 24. } else { -31. };
        write!(
            svg,
            r#"<g fill="{color}">
<path transform="translate(34 170) rotate({angle})" d="M0 -1.5H{}v-3.5L{length} 0l-12 5v-3.5H0Z"/>
<rect x="{}" y="{}" width="60" height="36" fill="white"/>
<text x="{x}" y="{y}" font-size="15">{}</text><text x="{x}" y="{}">{}</text></g>"#,
            length - 12.,
            x - 30.,
            y - 13.,
            model.name,
            y + 17.,
            pair(&model.predicted)
        )
        .unwrap();
    }
    write!(
        svg,
        r#"<path transform="translate({} {})" d="M0 -6L6 0 0 6 -6 0Z"/>
<path transform="translate(5 309)" d="M0 -6L6 0 0 6 -6 0Z"/>
<text x="19" y="314" text-anchor="start">Exact {} with inverse Hessian [[2.5, 1], [1, 1]]</text></g></g></svg>"#,
        34. + SCALE * exact[0],
        170. - SCALE * exact[1],
        pair(exact)
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted: 2 * models.len() + 3,
        skipped: 0,
        hidden_back_faces: 0,
    })
}
