//! See why spatial branch-and-bound can find a minimum before it can prove one.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin spatial_branch_and_bound`.
//! A plain run saves `Console Output.txt` and `spatial_branch_and_bound.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! Minimize `f(x) = (x² - 1)²` on [-2, 2]. The cost is a square.
//! It reaches zero at both -1 and 1. Can the search prove this in three boxes?
//!
//! The second derivative `12x² - 4` lies in [-4, 44] throughout the box.
//! On each interval [a, b], adding `2(x - a)(x - b)` raises the second derivative by 4.
//! The new curve is convex and stays on or below the cost curve.
//! This convex underestimator drops farthest below the cost at the midpoint.
//! The drop equals half the squared width. Halving the width reduces the drop to one quarter.
//!
//! On the original box the underestimator is `x⁴ - 7`. Its minimum is -7.
//! After splitting at zero, the two curves together give `x⁴ - 4|x| + 1`.
//! Each half has a horizontal tangent at its midpoint, where the value is -2.
//! Convexity on each half makes these tangents lower bounds.
//! The other half inherits -7 until the search checks it too.
//! See [`designopt_point::spatial_branch_and_bound`] for the method.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BLUE, FONT_FAMILY};
use designopt_point::constrained::ConstrainedCallbacks;
use designopt_point::intervals::Interval;
use designopt_point::spatial_branch_and_bound::{
    SpatialBranchAndBoundOptions, SpatialBranchAndBoundResult,
    spatial_branch_and_bound_with_callbacks,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

fn cost(x: f64) -> f64 {
    (x * x - 1.).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Inspect one spatial branch-and-bound split.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(cost(x[0]));
    let bounds = PointBounds::new(array![-2.], array![2.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    let options = SpatialBranchAndBoundOptions {
        max_iterations: 3,
        ..Default::default()
    };
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![4. * x[0] * (x[0].powi(2) - 1.)]);
    let result = spatial_branch_and_bound_with_callbacks(
        &mut problem,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        Some(&mut |_| Ok(vec![array![[Interval::new(-4., 44.)?]]])),
        None,
    )?;
    check_bounds(&result)?;
    say!(
        out,
        "The curvature is at least -4. The quadratic correction adds 4 to it."
    );
    for step in &result.history {
        say!(
            out,
            "Box [{}, {}] has lower bound {}. The global lower bound is {}.",
            step.bounds.lower()[0],
            step.bounds.upper()[0],
            step.node_bound.unwrap(),
            step.lower_bound.unwrap()
        );
    }
    say!(
        out,
        "The best cost is {} at x = {}. The search stops at the box limit with a gap of {}.",
        result.objective_value.unwrap(),
        result.point[0],
        result.absolute_gap.unwrap()
    );
    if out.folder().is_some() {
        out.write_svg("spatial_branch_and_bound.svg", &split_svg(&result))?;
    }
    out.finish()
}

/// Check the observed minima and the inherited bound against the two polynomial formulas.
fn check_bounds(result: &SpatialBranchAndBoundResult) -> Result<()> {
    if result.status != OptimizationStatus::MaxIterations
        || result.success
        || !result.bound_rigorous
        || result.history.len() != 3
        || result.relaxation_runs.len() != 3
        || result.objective_value != Some(0.)
        || result.point[0].abs() != 1.
        || result.lower_bound != Some(-2.)
        || result.absolute_gap != Some(2.)
    {
        return Err(DesignOptError::Numerical(
            "The third box must leave a gap of 2 at a best cost of zero.".into(),
        ));
    }
    for (i, step) in result.history.iter().enumerate() {
        let run = &result.relaxation_runs[i].result;
        let mid = (step.bounds.lower()[0] + step.bounds.upper()[0]) / 2.;
        let minimum = if i == 0 { -7. } else { -2. };
        if step.alpha[0] != 2.
            || run.point[0] != mid
            || run.objective_value != Some(minimum)
            || step.node_bound != Some(minimum)
            || step.lower_bound != Some(if i < 2 { -7. } else { -2. })
        {
            return Err(DesignOptError::Numerical(
                "Both midpoint minima must be checked before the global bound rises.".into(),
            ));
        }
    }
    Ok(())
}

/// Reconstruct each curve from its recorded bounds and shift. Both panels use the same scale.
fn split_svg(result: &SpatialBranchAndBoundResult) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let gold = "#956300";
    let [r, g, b] = BLUE;
    let blue = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "How does splitting a box raise the lower bound?";
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="770" viewBox="0 0 1280 770">
<title>{title}</title>
<desc>The original box has lower bound −7. Checking both halves raises it to −2. The best observed cost is zero.</desc>
<rect width="1280" height="770" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="640" y="49" font-size="32">{title}</text>
<text x="640" y="102" font-size="22" fill="{gray}">On [<tspan font-style="italic">a</tspan>, <tspan font-style="italic">b</tspan>], adding 2(<tspan font-style="italic">x</tspan> − <tspan font-style="italic">a</tspan>)(<tspan font-style="italic">x</tspan> − <tspan font-style="italic">b</tspan>) lowers the curve and raises its minimum second derivative from −4 to 0.</text>
<g text-anchor="start">
<path d="M206 155h36" stroke="{ink}" stroke-width="4"/>
<text x="251" y="162">Cost <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>) = (<tspan font-style="italic">x</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> − 1)</tspan><tspan dy="-8" font-size="15">2</tspan></text>
<path d="M480 155h36" stroke="{blue}" stroke-width="4"/>
<text x="525" y="162">Convex underestimator per box</text>
<path d="M844 155h36" stroke="{gold}" stroke-width="3" stroke-dasharray="10 5"/>
<text x="889" y="162">Checked lower bound</text>
</g>
<text transform="translate(43 405) rotate(-90)" font-size="22">Value</text>"#
    );
    let best = result.objective_value.unwrap();
    let gap = result.absolute_gap.unwrap();
    let py = |value: f64| 424. - 18. * value;
    let signed = |value: f64| value.to_string().replace('-', "−");
    for (center, label, indices) in [(346., "Original box", 0..1), (960., "Two halves", 1..3)] {
        let px = |x: f64| center + 120. * x;
        let first = &result.history[indices.start];
        let width = first.bounds.lengths()[0];
        let drop = first.alpha[0] * width.powi(2) / 4.;
        let bound = result.history[indices.end - 1].lower_bound.unwrap();
        let bottom = py(bound);
        write!(svg, r#"<text x="{center}" y="226" font-size="24">{label} of width {width}</text>
<text x="{center}" y="615" font-size="22">Design <tspan font-style="italic">x</tspan></text>
<text x="{center}" y="660">Midpoint drop<tspan dx="20">width</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8">/2 = {width}</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8">/2 = {drop}</tspan></text>
<text x="{center}" y="695" fill="{gold}">Global lower bound<tspan dx="20">{}</tspan></text>"#, signed(bound)).unwrap();
        for tick in [-7., -2., 0., 4., 9.] {
            let y = py(tick);
            write!(
                svg,
                r##"<path d="M{} {y}h504" stroke="#dce5ef" stroke-width="1.3"/>
<text x="{}" y="{}" text-anchor="end" fill="{gray}">{}</text>"##,
                center - 252.,
                center - 262.,
                y + 7.,
                signed(tick)
            )
            .unwrap();
        }
        for tick in [-2., -1., 0., 1., 2.] {
            write!(
                svg,
                r#"<text x="{}" y="588" fill="{gray}">{}</text>"#,
                px(tick),
                signed(tick)
            )
            .unwrap();
        }
        for i in indices.clone() {
            let step = &result.history[i];
            let (a, b) = (step.bounds.lower()[0], step.bounds.upper()[0]);
            let x = |k: i32| a + (b - a) * f64::from(k) / 300.;
            let curve = |x: f64| cost(x) + step.alpha[0] * (x - a) * (x - b);
            let mut original = String::new();
            let mut relaxed = String::new();
            for k in 0..=300 {
                let p = x(k);
                let q = x(300 - k);
                write!(original, "{:.2},{:.2} ", px(p), py(cost(p))).unwrap();
                write!(relaxed, "{:.2},{:.2} ", px(q), py(curve(q))).unwrap();
            }
            write!(
                svg,
                r##"<polygon fill="#e2eff8" points="{original}{relaxed}"/>
<polyline fill="none" stroke="{ink}" stroke-width="4" points="{original}"/>
<polyline fill="none" stroke="{blue}" stroke-width="3.6" points="{relaxed}"/>"##
            )
            .unwrap();
        }
        let inset = if indices.start == 0 { 0. } else { 15. };
        write!(
            svg,
            r#"<path d="M{} {bottom}h{}" stroke="{gold}" stroke-width="2.8" stroke-dasharray="10 5"/>"#,
            px(-2.) + inset,
            480. - inset
        ).unwrap();
        for i in indices {
            let mid = result.relaxation_runs[i].result.point[0];
            let x = px(mid);
            write!(
                svg,
                r#"<circle cx="{x}" cy="{bottom}" r="8" fill="{gold}" stroke="white" stroke-width="2"/>"#
            ).unwrap();
            if i > 0 && mid == result.point[0] {
                let y = py(best);
                write!(
                    svg,
                    r#"<text x="{x}" y="373">Best cost {best}</text>
<path d="M{x} 382V{}" stroke="{ink}" stroke-width="1.5"/>
<path transform="translate({x} {y})" d="M0 -10L10 0L0 10L-10 0Z" stroke="white" stroke-width="2"/>
<path d="M{} {y}h-13V{bottom}h13" stroke="{ink}" stroke-width="2.2" fill="none"/>
<text x="{}" y="{}">Gap {gap}</text>"#,
                    y - 10.,
                    px(-2.) + 8.,
                    px(-2.) + 33.,
                    (y + bottom) / 2. + 6.
                )
                .unwrap();
            } else {
                write!(
                    svg,
                    r#"<path d="M{x} {}V{}l-4 -8m4 8l4 -8" stroke="{ink}" stroke-width="2.5" stroke-linecap="round" fill="none"/>"#,
                    py(cost(mid)),
                    bottom - 12.
                ).unwrap();
            }
        }
    }
    write!(
        svg,
        r#"<text x="640" y="746" font-size="22">The search stops after the original box and its two halves. The gap is still {best} − ({}) = {gap}.</text>
</g></svg>"#,
        signed(result.lower_bound.unwrap())
    ).unwrap();
    SvgPlot {
        svg,
        plotted: result.history.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
