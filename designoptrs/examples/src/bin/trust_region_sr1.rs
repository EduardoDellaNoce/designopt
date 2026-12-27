//! Learn curvature from a rejected trust-region trial with the symmetric rank-one (SR1) update.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin trust_region_sr1`.
//! Add `-- --no-show` to save the views without opening them. Use `-- --no-save` to skip recording.
//!
//! The solver minimizes `f(x) = 2 x²` from x = −1. The initial model has the right value and slope.
//! Its curvature is too small, so the trial overshoots the minimum. The objective rises.
//! The solver keeps the starting design, but the rejected trial gives it a second slope.
//! In one dimension SR1 sets the curvature to the slope change divided by the displacement.
//! This gives the exact curvature of a quadratic because its slope is linear. For a general
//! smooth objective the quotient gives an average over the step.
//!
//! Would shrinking the trust radius alone help? The initial model would still take the largest
//! allowed step at the reduced radius. By symmetry this would leave the objective unchanged.
//! The open circles show this comparison. The solver never tried that design.
//! The updated model takes a shorter step to the minimum.
//!
//! Compare the two trials in the debugger. Why can the slope stay fixed as curvature changes?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::trust_region::{
    TrustRegionHessian, TrustRegionIteration, TrustRegionOptions, trust_region,
};
use ndarray::{ArrayView1, array};

/// Evaluate the objective for a single design.
fn objective(x: f64) -> f64 {
    2.0 * x * x
}

/// Return the slope supplied to the solver.
fn slope(x: f64) -> f64 {
    4.0 * x
}

/// A trial model expressed in the design coordinate.
struct Model {
    start: f64,
    value: f64,
    gradient: f64,
    curvature: f64,
}

impl Model {
    /// Recover the starting value from the reduction even when the solver accepted the trial.
    fn from_trial(trial: &TrustRegionIteration) -> Result<Self> {
        let missing = || DesignOptError::Numerical("The trial lacks model evidence.".into());
        Ok(Self {
            start: trial.starting_point[0],
            value: trial.trial_objective_value.ok_or_else(missing)?
                + trial.actual_reduction.ok_or_else(missing)?,
            gradient: trial.gradient.as_ref().ok_or_else(missing)?[0],
            curvature: trial.hessian.as_ref().ok_or_else(missing)?[[0, 0]],
        })
    }

    /// Predict the value at x using the step from this model's starting design.
    fn at(&self, x: f64) -> f64 {
        let step = x - self.start;
        self.value + self.gradient * step + self.curvature * step * step / 2.0
    }
}

/// Check the rejected trial and compare both models at the smaller radius.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Learn curvature from a rejected trial with the symmetric rank-one (SR1) update.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    let result = trust_region(
        &mut |point: ArrayView1<'_, f64>| Ok(objective(point[0])),
        array![-1.0].view(),
        &bounds,
        &TrustRegionOptions {
            hessian: TrustRegionHessian::Sr1,
            initial_radius: 8.0,
            ..Default::default()
        },
        Some(&mut |point: ArrayView1<'_, f64>| Ok(array![slope(point[0])])),
        None,
        None,
        None,
    )?;
    explain_steps(&out, &result)?;

    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| step.search_direction.view())
        .collect();
    show_path(
        &out,
        "SR1 trust region",
        &result.trajectory(),
        &bounds,
        |x| objective(x[0]),
        &directions,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::trust_region::TrustRegionResult,
) -> Result<()> {
    let [first, second] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected two trust-region trials.".into(),
        ));
    };
    let before = Model::from_trial(first)?;
    let after = Model::from_trial(second)?;
    let trial_x = first.trial_point[0];
    let curvature = (slope(trial_x) - before.gradient) / (trial_x - before.start);

    // Restrict the initial model's minimizing step to the second radius.
    let radius = second.trust_radius;
    let old_step = -before.gradient / before.curvature;
    let old_x = before.start + old_step.clamp(-radius, radius);
    if first.step_accepted
        || first.hessian_update_skipped != Some(false)
        || before.start != after.start
        || (after.curvature - curvature).abs() > 1e-12
        || (objective(old_x) - before.value).abs() > 1e-12
        || !second.step_accepted
        || !result.success
        || result.point[0].abs() > 1e-12
    {
        return Err(DesignOptError::Numerical(
            "The two trials did not demonstrate the curvature correction.".into(),
        ));
    }
    say!(out, "Minimize f(x) = 2 x² from x = {}.", before.start);
    say!(
        out,
        "At x = {trial_x}, the model predicted {}. The objective rose from {} to {}.",
        before.at(trial_x),
        before.value,
        objective(trial_x)
    );
    say!(
        out,
        "The slope changed from {} to {}. SR1 updated the curvature from {} to {}.",
        before.gradient,
        slope(trial_x),
        before.curvature,
        after.curvature
    );
    say!(
        out,
        "At radius {radius}, the initial model would propose x = {old_x} with no decrease."
    );
    say!(
        out,
        "The updated model reached the minimum at x = {}.",
        result.point[0]
    );
    if out.folder().is_some() {
        let figure = comparison_svg(first, second, &before, &after, old_x);
        out.write_svg("trust_region_sr1.svg", &figure)?;
    }
    say!(
        out,
        "Final cost {:.5e}   minimum 0 at x = 0",
        objective(result.point[0])
    );
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    Ok(())
}

/// Overlay the two exact parabolas and connect each prediction to the corresponding objective.
fn comparison_svg(
    first: &TrustRegionIteration,
    second: &TrustRegionIteration,
    before: &Model,
    after: &Model,
    old_x: f64,
) -> SvgPlot {
    let x = |design: f64| 440.0 + 118.0 * design;
    let y = |value: f64| 384.0 - 15.0 * value;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let red = hex(BAD_COLOR);
    let good_text = hex(darker_color(GOOD_COLOR, 0.75));
    let bad_text = hex(darker_color(BAD_COLOR, 0.7));
    let label = |value: f64| {
        value.to_string().replace(
            '-',
            r##"<tspan stroke="currentColor" stroke-width="0.35">−</tspan>"##,
        )
    };
    let title = "SR1 learns the curvature from a rejected step";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="840" height="556" viewBox="0 0 840 556">
<title>{title}</title><desc>Open circles show the initial model's alternative at the reduced radius. The solver took the green step.</desc>
<rect width="840" height="556" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="15" fill="#192d41" color="#192d41">
<text x="420" y="25" font-size="20">{title}</text>
<text x="420" y="51" font-size="16">Rejection keeps x = {} and reduces the trust radius from {} to {}.</text>
<text x="440" y="547" font-size="16">Design x</text>
<text transform="translate(20 294) rotate(-90)" font-size="16">Value</text>"##,
        label(before.start),
        first.trust_radius,
        second.trust_radius
    );
    for tick in -3..=3 {
        write!(
            svg,
            r#"<text x="{}" y="525">{}</text>"#,
            x(f64::from(tick)),
            label(f64::from(tick))
        )
        .unwrap();
    }
    for tick in (-8..=20).step_by(4) {
        let row = y(f64::from(tick));
        write!(
            svg,
            r##"<path d="M66 {row}H820" stroke="#dce3eb"/>
<text x="55" y="{}" text-anchor="end">{}</text>"##,
            row + 5.0,
            label(f64::from(tick))
        )
        .unwrap();
    }
    // For a quadratic Bézier curve the midpoint weights are 1/4, 1/2, 1/4.
    for (model, color, dash) in [(before, &purple, "11 6"), (after, &blue, "none")] {
        let left = y(model.at(-3.0));
        let right = y(model.at(3.0));
        let control = 2.0 * y(model.at(0.0)) - (left + right) / 2.0;
        write!(svg, r#"<path d="M{} {left}Q{} {control} {} {right}" fill="none" stroke="{color}" stroke-width="3.6" stroke-dasharray="{dash}"/>"#,
            x(-3.0), x(0.0), x(3.0)).unwrap();
    }
    let trial_x = first.trial_point[0];
    let prediction = before.value - first.predicted_reduction;
    let measured = first.trial_objective_value.expect("checked model evidence");
    for design in [trial_x, old_x] {
        write!(
            svg,
            r##"<path d="M{} {}V{}" stroke="#8292a5" stroke-dasharray="3 4" stroke-width="1.7"/>"##,
            x(design),
            y(before.at(design)),
            y(objective(design))
        )
        .unwrap();
    }
    for (model, color) in [(before, &purple), (after, &blue)] {
        write!(
            svg,
            r#"<circle cx="{}" cy="{}" r="5" stroke="{color}" stroke-width="2" fill="white"/>"#,
            x(old_x),
            y(model.at(old_x))
        )
        .unwrap();
    }
    let accepted_x = second.point[0];
    write!(
        svg,
        r##"
<g stroke="white" stroke-width="1.5">
<circle cx="{}" cy="{}" r="7" fill="#192d41"/>
<circle cx="{}" cy="{}" r="7" fill="{purple}"/>
<path transform="translate({} {})" d="M0 -9L9 0L0 9L-9 0Z" fill="{green}"/>
<path transform="translate({} {})" d="M-7 -7L7 7M-7 7L7 -7" stroke="{red}" stroke-width="5"/>
</g>
<g font-size="16">
<text x="199" y="224" text-anchor="start" fill="{blue}">Objective f(x) = 2x<tspan dy="-6" font-size="12">2</tspan></text>
<text x="199" y="244" text-anchor="start" fill="{blue}">SR1 matches it with B = {}</text>
<path d="M356 450L437 410" stroke="{purple}"/>
<text x="368" y="466" text-anchor="end" fill="{purple}">Initial model, B = {}</text>
<text x="336" y="179" text-anchor="end">Updated curvature B =</text>
<text x="394" y="167">slope change</text><text x="394" y="192">step</text>
<path d="M345 174H443M477 174H565" stroke="#192d41"/>
<text x="460" y="179">=</text>
<text x="521" y="167">{} <tspan stroke="currentColor" stroke-width="0.35">−</tspan> ({})</text><text x="521" y="192">{} <tspan stroke="currentColor" stroke-width="0.35">−</tspan> ({})</text>
<text x="586" y="179">= {}</text>
</g>"##,
        x(before.start),
        y(before.value),
        x(trial_x),
        y(prediction),
        x(accepted_x),
        y(second.objective_value),
        x(trial_x),
        y(measured),
        after.curvature,
        before.curvature,
        slope(trial_x),
        label(before.gradient),
        trial_x,
        label(before.start),
        after.curvature
    )
    .unwrap();
    write!(
        svg,
        r##"
<g text-anchor="end">
<text x="295" y="356">Kept after rejection ({}, {})</text>
<text x="295" y="375">Slope {}</text>
<text x="766" y="106" fill="{bad_text}">Rejected ({trial_x}, {measured})</text>
<text x="766" y="126" fill="{bad_text}">Slope {}</text>
<text x="779" y="492" fill="{purple}" color="{purple}">Predicted ({trial_x}, {})</text>
</g>
<text x="440" y="340" fill="{good_text}">Accepted next ({accepted_x}, {})</text>
<path d="M440 347V373" stroke="{green}"/>
<g fill="{purple}">
<path d="M567 354H590" stroke="{blue}"/>
<text x="687" y="340">At radius {},</text>
<text x="687" y="358">the old model gives x = {old_x}.</text>
<text x="687" y="376">f({old_x}) = {} gives no decrease.</text>
</g></g></svg>"##,
        label(before.start),
        before.value,
        label(before.gradient),
        slope(trial_x),
        label(prediction),
        second.objective_value,
        second.trust_radius,
        objective(old_x)
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: 8,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
