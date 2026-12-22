//! Compare ordinary least squares and Huber loss after shifting one observation.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin robust_fit`.
//! A plain run saves the console output and `robust_fit.svg` below `RESULTS` and opens
//! the figure index. Add `--no-show` to keep the viewer closed or `--no-save` to skip recording.
//!
//! Nine observations start on the line `y = x + 3`. We raise the last value by 12.
//! Gauss-Newton fits `y = a x + b` to all nine observations twice from the same start.
//! Only the loss changes. The left panel compares both slopes with the original slope of one.
//! Each bracket gives the absolute residual of the shifted observation at one fit.
//!
//! A residual r is the fitted value minus the observation. Each observation adds
//! a term f(r) to the cost. The right panel shows the absolute derivative of that term.
//! Ordinary least squares gives `|r|`. Huber gives `min(|r|, C)` for loss scale C.
//! The signed derivative times x contributes to the slope gradient, so the input
//! still matters even where Huber caps the derivative.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::least_squares::{GaussNewtonOptions, LeastSquaresLoss, gauss_newton};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Huber transition in response units. Both runs count residuals against this scale.
const SCALE: f64 = 1.0;

/// The fitted line and the effect of the last observation on its cost.
struct Fit {
    /// Coefficient of x.
    slope: f64,
    /// Response at x = 0.
    intercept: f64,
    /// Absolute residual at the shifted observation.
    error: f64,
    /// Absolute derivative of the last cost term with respect to its residual.
    derivative: f64,
}

/// Fit all rows with an exact Jacobian. Require a verified stationary point.
fn fit_line(
    out: &RunOutput,
    x: &Array1<f64>,
    y: &Array1<f64>,
    loss: LeastSquaresLoss,
) -> Result<Fit> {
    let mut residual = |p: ArrayView1<'_, f64>| Ok(x * p[0] + p[1] - y);
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(Array2::from_shape_fn((x.len(), 2), |(i, j)| {
            if j == 0 { x[i] } else { 1.0 }
        }))
    };
    let mut options = GaussNewtonOptions::default();
    options.common.loss = loss;
    options.common.loss_scale = SCALE;
    options.common.retain_history = false;
    let result = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &options,
        Some(&mut jacobian),
        None,
    )?;
    if !result.success {
        return Err(DesignOptError::Numerical(format!(
            "{} fit stopped. {}",
            loss.as_str(),
            result.message
        )));
    }
    let slope = result.point[0];
    let intercept = result.point[1];
    let error = result.final_residuals.as_ref().unwrap()[x.len() - 1].abs();
    let (name, derivative) = if loss == LeastSquaresLoss::Huber {
        ("Huber", error.min(SCALE))
    } else {
        ("Ordinary least squares", error)
    };
    say!(
        out,
        "{name} gives y = {slope:.4} x + {intercept:.4}. Residuals above {SCALE} in magnitude = {} of {}.",
        result.outlier_count.unwrap(),
        x.len()
    );
    Ok(Fit {
        slope,
        intercept,
        error,
        derivative,
    })
}

/// Check the effect of the shift on the fitted slopes and cost derivatives before drawing.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare ordinary least squares and Huber loss after shifting one observation.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let x = Array1::range(0.0, 9.0, 1.0);
    let mut y = &x + 3.0;
    y[8] += 12.0;
    say!(
        out,
        "The original line is y = x + 3. At x = 8 the observation rises from 11 to 23."
    );
    let ordinary = fit_line(&out, &x, &y, LeastSquaresLoss::Linear)?;
    let huber = fit_line(&out, &x, &y, LeastSquaresLoss::Huber)?;
    if !((huber.slope - 1.0).abs() < (ordinary.slope - 1.0).abs()
        && huber.error > ordinary.error
        && huber.derivative < ordinary.derivative)
    {
        return Err(DesignOptError::Numerical("The fits did not show the expected reduction in the effect of the shifted observation.".into()));
    }
    say!(
        out,
        "The counts depend on the fit. Only one observation changed."
    );
    say!(
        out,
        "At x = 8, the absolute cost derivative falls from {:.2} to {:.2}.",
        ordinary.derivative,
        huber.derivative
    );
    if out.folder().is_some() {
        out.write_svg("robust_fit.svg", &fit_svg(&x, &y, &ordinary, &huber))?;
    }
    out.finish()
}

/// Draw the two residual brackets and reuse their lengths as inputs to the derivative curves.
/// Only fixed lesson labels, numeric values and palette colors enter the SVG.
fn fit_svg(x: &Array1<f64>, y: &Array1<f64>, ordinary: &Fit, huber: &Fit) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let title = "Huber loss limits the effect of one shifted observation";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="820" height="496" viewBox="0 0 820 496">
<title>{title}</title>
<desc>Both fits use all nine observations. The brackets and diamonds show the same absolute residuals.</desc>
<rect width="820" height="496" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14" fill="#192839">
<text x="410" y="24" font-size="18">{title}</text>
<g font-size="16"><text x="218" y="51">Both fits use all nine observations</text>
<text x="640" y="51">Derivative of one cost term f(r)</text></g>
<g fill="#42546a"><text x="218" y="73">Eight follow y = x + 3. The diamond is 12 above it.</text>
<text x="640" y="73">Diamonds mark the shifted observation</text></g>
<text transform="translate(21 235) rotate(-90)" font-size="16">Response y</text>
<text transform="translate(438 235) rotate(-90)" font-size="16">Absolute cost derivative |df/dr|</text>
<text x="188" y="423" font-size="16">Input x</text>
<text x="640" y="423" font-size="16">Absolute residual |r|</text>"##
    );
    // Both panels have six vertical intervals. The response scale is twice the derivative scale.
    for i in 0..=6 {
        let row = 379 - 48 * i;
        let col = 496 + 48 * i;
        write!(
            svg,
            r##"<path d="M68 {row}H380 M496 {row}H784 M{col} 91V379" stroke="#dce3eb"/>
<text x="55" y="{}" text-anchor="end">{}</text>
<text x="483" y="{}" text-anchor="end">{}</text>
<text x="{col}" y="399">{}</text>"##,
            row + 5,
            4 * i,
            row + 5,
            2 * i,
            2 * i
        )
        .unwrap();
    }
    let input = |v: f64| 68.0 + 30.0 * v;
    let response = |v: f64| 379.0 - 12.0 * v;
    for &v in x {
        let col = input(v);
        write!(
            svg,
            r##"<path d="M{col} 91V379" stroke="#dce3eb"/><text x="{col}" y="399">{v}</text>"##
        )
        .unwrap();
    }

    // A bracket starts at the shifted value and ends at the fitted response for the same x.
    let last = input(x[8]);
    let top = response(y[8]);
    write!(
        svg,
        r##"<path d="M68 343L{last} 247 M233 277V319" stroke="#657588" stroke-width="1.3"/>
<text x="233" y="337" fill="#47576a">Original slope 1</text>"##
    )
    .unwrap();
    for (fit, color, dash, bar, label) in [
        (ordinary, &blue, "7 4", 283.0, 271.0),
        (huber, &purple, "none", 339.0, 353.0),
    ] {
        let intercept = response(fit.intercept);
        let end = response(fit.slope * x[8] + fit.intercept);
        let middle = (top + end) / 2.0;
        write!(
            svg,
            r#"<g stroke="{color}" stroke-dasharray="{dash}" fill="none">
<path d="M68 {intercept:.2}L{last} {end:.2}" stroke-width="2.6"/>
<path d="M{last} {top}H{bar}V{end:.2}H{last}" stroke-width="1.5" stroke-dasharray="none"/></g>
<g transform="translate({label} {middle:.2}) rotate(-90)">
<rect x="-40" y="-10" width="80" height="20" fill="white"/>
<text y="5" font-size="15" fill="{color}">|r| = {:.2}</text></g>"#,
            fit.error
        )
        .unwrap();
    }
    write!(svg, r##"<text stroke="white" stroke-width="4" paint-order="stroke fill" x="249" y="173" text-anchor="end" fill="{blue}">Least squares, slope {:.2}</text>
<path d="M{last} {:.2}L346 265" stroke="{purple}"/>
<text stroke="white" stroke-width="4" paint-order="stroke fill" x="374" y="280" text-anchor="end" fill="{purple}">Huber, slope {:.2}</text>
<path d="M{last} {top}m0 -7l7 7 -7 7 -7 -7Z"/>"##, ordinary.slope, response(huber.slope * x[8] + huber.intercept), huber.slope).unwrap();
    for (&v, &value) in x.iter().zip(y).take(8) {
        write!(
            svg,
            r#"<circle cx="{}" cy="{}" r="4.3" stroke="white"/>"#,
            input(v),
            response(value)
        )
        .unwrap();
    }

    // The two derivatives coincide up to the Huber scale. Draw the dashes on top.
    let error_x = |v: f64| 496.0 + 24.0 * v;
    let derivative_y = |v: f64| 379.0 - 24.0 * v;
    write!(
        svg,
        r##"<g fill="none" stroke-width="2.6">
<path d="M496 379L{} {}H784" stroke="{purple}"/>
<path d="M496 379L784 91" stroke="{blue}" stroke-dasharray="7 4"/></g>
<g stroke="white" stroke-width="4" paint-order="stroke fill">
<text x="535" y="261">Huber scale</text><text x="535" y="279">C = {SCALE}</text></g>
<path d="M531 286L520 350l-4 -8m4 8l6 -6" stroke="#192839" fill="none"/>"##,
        error_x(SCALE),
        derivative_y(SCALE)
    )
    .unwrap();
    for (fit, color, label) in [(ordinary, blue, "Least squares"), (huber, purple, "Huber")] {
        let col = error_x(fit.error);
        let row = derivative_y(fit.derivative);
        write!(
            svg,
            r#"<g transform="translate({col:.2} {row:.2})" fill="{color}" text-anchor="end">
<path d="M0 -7L7 0 0 7 -7 0Z"/><text x="-10" y="-33">{label}</text>
<text x="-10" y="-15">({:.2}, {:.2})</text></g>"#,
            fit.error, fit.derivative
        )
        .unwrap();
    }
    write!(svg, r#"<text x="410" y="452" font-size="15">At x = 8, the slope gradient contribution |x df/dr| falls from {:.2} for least squares to {:.2} for Huber.</text>
<text x="410" y="478" font-size="16">Huber caps |df/dr| at 1. A large |x| can still amplify the slope gradient.</text>
</g></svg>"#, x[8] * ordinary.derivative, x[8] * huber.derivative).unwrap();
    SvgPlot {
        svg,
        plotted: x.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
