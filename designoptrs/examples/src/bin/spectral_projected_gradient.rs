//! See why spectral projected gradient can accept a higher objective.
//!
//! Both runs minimize `f(x) = x1² / 2 + 3 x2²` from (10, 1). The first step lowers
//! the objective from 53 to 24.5. How much of the second step can each run take?
//!
//! For displacement s and gradient change y, the first Barzilai–Borwein formula
//! estimates inverse curvature as `σ = (s · s) / (s · y)`. The trial `x − σ g`
//! crosses the upper bound on the second coordinate. Projection clips that
//! coordinate. The direction d goes from the current point to this clipped trial.
//!
//! The Armijo test accepts a fraction t if `f(x + t d) ≤ reference + c t (g · d)`.
//! The reference is the largest recent accepted value. A one-value window demands
//! a decrease from 24.5. A two-value window still includes 53, so it allows a rise.
//! Here both runs use c = 0.1 to make the slopes visible. The curve shows the exact
//! quadratic along d. The markers show solver observations.
//! See [`designopt_point::spectral_projected_gradient`] for the stationarity test.
//!
//! Compare `decision.svg` with the two-value run in `progress.svg`. How long does the rise last?
//! Run `cargo run -p designopt-examples --bin spectral_projected_gradient` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{show_path, show_search};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::spectral_projected_gradient::{
    SpectralProjectedGradientIteration, SpectralProjectedGradientOptions,
    SpectralProjectedGradientResult, spectral_projected_gradient,
};
use designopt_point::trajectory::RetainedTrajectory;
use ndarray::{ArrayView1, array};

const DECREASE_FRACTION: f64 = 0.1;

fn objective(x: ArrayView1<'_, f64>) -> f64 {
    0.5 * x[0].powi(2) + 3.0 * x[1].powi(2)
}

/// Check the projection, both Armijo decisions and the decrease that follows the rise.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Compare spectral projected gradient with one or two accepted values in the reference window.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-10.0, -5.0], array![10.0, 3.0])?;
    let minimize =
        |bounds: &PointBounds, memory: usize| -> Result<SpectralProjectedGradientResult> {
            let result = spectral_projected_gradient(
                &mut |x: ArrayView1<'_, f64>| Ok(objective(x)),
                array![10.0, 1.0].view(),
                bounds,
                &SpectralProjectedGradientOptions {
                    memory,
                    sufficient_decrease_fraction: DECREASE_FRACTION,
                    gradient_tolerance: 1e-8,
                    ..Default::default()
                },
                Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0], 6.0 * x[1]])),
                None,
            )?;
            if !result.success
                || !result.point.iter().all(|x| x.abs() < 1e-8)
                || result.history.len() < 3
            {
                return Err(DesignOptError::Numerical(format!(
                    "Window length {memory} must reach the minimum after at least three steps. {}",
                    result.message
                )));
            }
            Ok(result)
        };
    let one = minimize(&bounds, 1)?;
    let two = minimize(&bounds, 2)?;
    explain_steps(&out, &bounds, &one, &two)?;

    for (memory, result) in [(1, &one), (2, &two)] {
        let feasible = result
            .history
            .iter()
            .all(|row| bounds.contains(row.point.view()));
        say!(
            out,
            "Window {memory}   {} after {} iterations and {} evaluations. Entire path feasible {feasible}.",
            result.status.as_str(),
            result.n_iterations,
            result.counts.objective
        );
        if !feasible {
            return Err(DesignOptError::Numerical(
                "The projected path left its bounds.".into(),
            ));
        }
    }
    let directions: Vec<_> = two
        .history
        .iter()
        .map(|row| {
            row.search_direction
                .as_ref()
                .expect("retained direction")
                .view()
        })
        .collect();
    show_path(
        &out,
        "Spectral projected gradient, two values",
        &two.trajectory(),
        &bounds,
        objective,
        &directions,
    )?;
    let full = &two.history[1];
    let d = &directions[1];
    let search = full.line_search.clone().expect("retained search").into();
    show_search(
        &out,
        "",
        full.iteration,
        &search,
        full.step_size,
        full.objective_value,
        |t| objective((&full.starting_point + t * d).view()),
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    one: &SpectralProjectedGradientResult,
    two: &SpectralProjectedGradientResult,
) -> Result<()> {
    let half = &one.history[1];
    let first = &two.history[0];
    let full = &two.history[1];
    let following = &two.history[2];

    let g = full.gradient.as_ref().expect("retained gradient");
    let d = full.search_direction.as_ref().expect("retained direction");
    let s = &first.point - &first.starting_point;
    let y = g - first.gradient.as_ref().expect("retained gradient");
    let sigma = s.dot(&s) / s.dot(&y);
    let unbounded = &full.starting_point - sigma * g;
    let slope = g.dot(d);
    let change = DECREASE_FRACTION * slope;
    let rejected = half
        .line_search
        .as_ref()
        .expect("retained search")
        .history
        .get(1);
    if !(half.starting_point == full.starting_point
        && half.search_direction == full.search_direction
        && (full.spectral_step - sigma).abs() < 1e-12
        && unbounded[1] > bounds.upper()[1]
        && full.point == bounds.clip(unbounded.view())?
        && half.reference_value == first.objective_value
        && Some(full.reference_value) == two.initial_objective_value
        && rejected.is_some_and(|trial| {
            trial.point == full.point && trial.objective_value == Some(full.objective_value)
        })
        && half.step_size == 0.5
        && full.step_size == 1.0
        && half.objective_value <= half.reference_value + half.step_size * change
        && full.objective_value > half.reference_value + change
        && full.objective_value <= full.reference_value + change
        && full.objective_value > first.objective_value
        && following.objective_value < first.objective_value)
    {
        return Err(DesignOptError::Numerical(
            "The two searches must disagree on the full trial and the rise must be temporary."
                .into(),
        ));
    }
    say!(
        out,
        "Step 1 lowers the objective from {} to {}.",
        full.reference_value,
        first.objective_value
    );
    say!(
        out,
        "Step 2 uses spectral scale {sigma:.4}. Projection clips the second coordinate from {:.3} to {}.",
        unbounded[1],
        full.point[1]
    );
    say!(
        out,
        "The projected direction is {d:.4}. Its initial slope is {slope:.2}."
    );
    for (memory, step) in [(1, half), (2, full)] {
        say!(
            out,
            "Window length {memory} gives a full-step limit of {:.2}. The solver accepts t = {} with value {:.2}.",
            step.reference_value + change,
            step.step_size,
            step.objective_value
        );
    }
    say!(
        out,
        "With two values, the objective falls to {:.2} on step 3. Both runs reach the origin within tolerance.",
        following.objective_value
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &search_svg(half, full, slope, unbounded[1]))?;
    }
    Ok(())
}

/// Compare the two limits on the same segment. A quadratic Bézier curve represents the objective exactly.
fn search_svg(
    half: &SpectralProjectedGradientIteration,
    full: &SpectralProjectedGradientIteration,
    slope: f64,
    raw_second: f64,
) -> SvgPlot {
    let x = |t: f64| 100.0 + 760.0 * t;
    let y = |value: f64| 522.0 - 7.0 * value;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.76));
    let purple = hex(darker_color(item_color(3), 0.85));
    let ink = "#12283d";
    let title = "A two-value window accepts the full step despite a rise";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="920" height="600" viewBox="0 0 920 600">
<title>{title}</title>
<desc>The dark curve shows the objective along the projected direction. The full trial falls between the two Armijo limits. The half trial lies below both.</desc>
<rect width="920" height="600" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="460" y="33" font-size="25">{title}</text>
<text x="460" y="67" fill="#354861">At step 2, the spectral scale σ <tspan stroke="#354861" stroke-width="0.65">=</tspan> {:.3} sends the second coordinate to {raw_second:.2}. Projection clips it to {}.</text>
<text transform="translate(24 312) rotate(-90)" font-size="19">Objective value</text>
<text x="480" y="583" font-size="19">Fraction t of the projected step</text>
<g font-size="16">"##,
        full.spectral_step, full.point[1]
    );
    let upper = |t: f64| y(full.reference_value + t * DECREASE_FRACTION * slope);
    let lower = |t: f64| y(half.reference_value + t * DECREASE_FRACTION * slope);
    let (a, b) = (upper(0.0), upper(1.0));
    let (c, e) = (lower(0.0), lower(1.0));
    write!(
        svg,
        r##"<path d="M100 {a}L860 {b}V{e}L100 {c}Z" fill="#eaf2fc"/>"##
    )
    .unwrap();
    for tick in (0..=60).step_by(10) {
        let v = y(f64::from(tick));
        write!(svg, r##"<path d="M75 {v}H885" stroke="#dce3eb"/><text x="63" y="{}" text-anchor="end">{tick}</text>"##, v + 5.0).unwrap();
    }
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0] {
        write!(svg, r#"<text x="{}" y="548">{tick}</text>"#, x(tick)).unwrap();
    }

    write!(
        svg,
        r##"</g>
<path d="M100 {a}L860 {b}" stroke="{blue}" stroke-width="2.8" stroke-dasharray="10 6"/>
<path d="M100 {c}L860 {e}" stroke="{purple}" stroke-width="2.8" stroke-dasharray="11 5 3 5"/>
<text x="100" y="{}" text-anchor="start" fill="{blue}">Before step 1, f <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {:.2}</text>
<text x="480" y="{}" fill="{blue}">Two-value Armijo limit, c <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {DECREASE_FRACTION}</text>
<text x="480" y="{}" fill="{purple}">One-value Armijo limit, c <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {DECREASE_FRACTION}</text>
<text x="480" y="226" fill="#354861">Only the two-value test accepts this range</text>
<text x="860" y="{}" text-anchor="end" fill="{blue}">{:.2}</text>
<text x="860" y="{}" text-anchor="end" fill="{purple}">{:.2}</text>"##,
        a - 13.0,
        full.reference_value,
        upper(0.5) - 17.0,
        lower(0.5) - 17.0,
        b - 14.0,
        full.reference_value + DECREASE_FRACTION * slope,
        e + 24.0,
        half.reference_value + DECREASE_FRACTION * slope,
    )
    .unwrap();

    // At t = 0 the Bézier derivative equals twice the difference from the start to the control point.
    let start = objective(full.starting_point.view());
    let control = y(start + 0.5 * slope);
    let end = y(objective(full.point.view()));
    let (hx, hy) = (x(half.step_size), y(half.objective_value));
    let (fx, fy) = (x(full.step_size), y(full.objective_value));
    write!(svg, r#"<path d="M100 {c}Q480 {control} 860 {end}" fill="none" stroke="{ink}" stroke-width="4"/>
<g stroke="white" stroke-width="2">
<circle cx="100" cy="{c}" r="8"/>
<rect transform="translate({hx} {hy})" x="-8" y="-8" width="16" height="16" fill="{purple}"/>
<path transform="translate({fx} {fy})" d="M0 -11L11 0L0 11L-11 0Z" fill="{blue}"/>
</g>
<text x="112" y="{}" text-anchor="start">Step 2 starts at f <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {start:.2}</text>
<text x="{hx}" y="{}" fill="{purple}">Half step accepted with one value, f <tspan stroke="{purple}" stroke-width="0.65">=</tspan> {:.2}</text>
<text x="848" y="{}" text-anchor="end" fill="{blue}">Full step accepted with two values, f <tspan stroke="{blue}" stroke-width="0.65">=</tspan> {:.2}</text>
</g></svg>"#, c - 18.0, hy + 34.0, half.objective_value, fy - 20.0, full.objective_value).unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
