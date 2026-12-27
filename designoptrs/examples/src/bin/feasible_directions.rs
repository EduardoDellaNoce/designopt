//! See how a nearby inequality changes the first feasible direction.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin feasible_directions`.
//! A plain run saves `Console Output.txt` and `feasible_directions.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! Both runs minimize `-x1 - x2/2` from the origin with `x2 <= 0.25`.
//! Raising either coordinate lowers the objective. The slack is the distance
//! from the start to the horizontal limit. The box bounds are far away.
//!
//! Zoutendijk omits the inequality when choosing the direction d because the
//! slack exceeds the activity tolerance. The line search still checks the
//! inequality. It halves the step length twice to reach the limit.
//!
//! Topkis-Veinott keeps the inequality. The common improvement margin b must
//! satisfy both `b <= d1 + d2/2` and `b <= 0.25 - d2`. Increasing d1 helps the
//! first bound and leaves the second unchanged. At d1 = 1 the two bounds
//! agree at d2 = -0.5. This maximizes b.
//! The direction points into the feasible region, so the full step fits.
//!
//! Each solid segment ends at the accepted point α d. The dashed extension
//! ends at d. Both runs stop after one iteration to compare the first steps.
//! See [`designopt_point::feasible_directions`] for the two direction programs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    NonlinearConstraints,
};
use designopt_point::feasible_directions::{
    FeasibleDirectionsDiagnostics, FeasibleDirectionsOptions, FeasibleDirectionsVariant,
    feasible_directions_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};

const LIMIT: f64 = 0.25;

/// Keep the solver's direction and the observed endpoint together.
struct Step {
    search: FeasibleDirectionsDiagnostics,
    point: Array1<f64>,
    decrease: f64,
}

fn first_step(variant: FeasibleDirectionsVariant) -> Result<Step> {
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[1] - LIMIT], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0, -0.5]);
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[0.0, 1.0]],
            equality: Array2::zeros((0, 2)),
        })
    };
    let result = feasible_directions_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0] - x[1] / 2.0),
        array![0.0, 0.0].view(),
        &PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?,
        &mut constraints,
        &FeasibleDirectionsOptions {
            common: ConstrainedOptions {
                max_iterations: 1,
                ..Default::default()
            },
            variant,
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;

    if result.status != OptimizationStatus::MaxIterations || result.feasible != Some(true) {
        return Err(DesignOptError::Numerical(format!(
            "Expected one feasible step from {variant:?}. {}",
            result.message
        )));
    }
    let first = result
        .history
        .into_iter()
        .next()
        .expect("one recorded step");
    let search = first.feasible_directions.expect("retained direction");
    let decrease = result.initial_objective_value.expect("evaluated start") - first.objective_value;
    Ok(Step {
        search,
        point: first.point,
        decrease,
    })
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare two ways to choose a direction near an inactive inequality.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let topkis = first_step(FeasibleDirectionsVariant::TopkisVeinott)?;
    let zoutendijk = first_step(FeasibleDirectionsVariant::Zoutendijk)?;
    let epsilon = zoutendijk
        .search
        .epsilon
        .expect("Zoutendijk activity tolerance");

    if !(epsilon < LIMIT
        && zoutendijk.search.line_search_iterations == 3
        && zoutendijk.search.step_size == LIMIT
        && topkis.search.line_search_iterations == 1
        && topkis.search.step_size == 1.0
        && topkis.decrease > zoutendijk.decrease)
    {
        return Err(DesignOptError::Numerical(
            "Expected two halvings for Zoutendijk and a larger decrease with the full Topkis-Veinott step.".into(),
        ));
    }
    say!(
        out,
        "The slack {LIMIT} at the origin exceeds the Zoutendijk activity tolerance {epsilon}."
    );
    for (name, step, expected) in [
        ("Zoutendijk", &zoutendijk, array![1.0, 1.0]),
        ("Topkis-Veinott", &topkis, array![1.0, -0.5]),
    ] {
        let direction = &step.search.direction;
        let alpha = step.search.step_size;
        // At the origin, the accepted point must equal the scaled direction.
        if !(direction - &expected).iter().all(|d| d.abs() < 1e-12)
            || !(&step.point - direction * alpha)
                .iter()
                .all(|d| d.abs() < 1e-12)
        {
            return Err(DesignOptError::Numerical(format!(
                "The {name} direction or endpoint differs from the geometric prediction."
            )));
        }
        say!(
            out,
            "{name} selects d = {direction:.2} and accepts α = {alpha} on trial {}.",
            step.search.line_search_iterations
        );
        say!(
            out,
            "At {:.2} the objective has fallen by {:.3}.",
            step.point,
            step.decrease
        );
    }
    if out.folder().is_some() {
        out.write_svg(
            "feasible_directions.svg",
            &directions_svg(&topkis, &zoutendijk, epsilon),
        )?;
    }
    out.finish()
}

/// Use one scale for both coordinates so the arrows preserve their slopes.
fn directions_svg(topkis: &Step, zoutendijk: &Step, epsilon: f64) -> SvgPlot {
    let scale = 260.0;
    let x = |p: f64| 284.0 + scale * p;
    let y = |p: f64| 394.0 - scale * p;
    let limit_y = y(LIMIT);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let purple = hex(darker_color(item_color(3), 0.83));
    let blue = hex(item_color(0));
    let blue_text = hex(darker_color(item_color(0), 0.8));
    let ink = "#12283d";
    let gray = "#465b70";
    let title = "Topkis-Veinott includes slack in the direction model";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="695" viewBox="0 0 900 695">
<title>{title}</title>
<desc>Solid arrows reach the accepted points. The dashed extension shows where a full Zoutendijk step would end. Topkis-Veinott takes a full step into the feasible region.</desc>
<rect width="900" height="695" fill="white"/>
<g font-family="{FONT_FAMILY}" fill="{ink}" font-size="19">
<g text-anchor="middle">
<text x="450" y="34" font-size="26">{title}</text>
<text x="450" y="68" fill="{gray}">Minimize <tspan stroke="{gray}" stroke-width="0.65">−</tspan>x<tspan dy="4" font-size="15">1</tspan><tspan dy="-4"> <tspan stroke="{gray}" stroke-width="0.65">−</tspan> x</tspan><tspan dy="4" font-size="15">2</tspan><tspan dy="-4"> / 2 from the origin with x</tspan><tspan dy="4" font-size="15">2</tspan><tspan dy="-4"> at most {LIMIT}</tspan></text>
<text x="450" y="97" fill="{gray}">Each component of d lies between <tspan stroke="{gray}" stroke-width="0.65">−</tspan>1 and 1.</text>
<path d="M78 {limit_y}H874V614H78Z" fill="#edf5f0"/>
<path d="M78 {limit_y}H874" stroke="{gray}" stroke-width="2"/>
<text x="476" y="675" font-size="22">x<tspan dy="4" font-size="16">1</tspan></text>
<text x="21" y="360" font-size="22">x<tspan dy="4" font-size="16">2</tspan></text>
<g font-size="17">"##
    );
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0] {
        write!(svg, r#"<text x="{}" y="640">{tick}</text>"#, x(tick)).unwrap();
    }
    for tick in [-0.5, 0.0, 0.5, 1.0] {
        let label = tick.to_string().replace(
            '-',
            &format!(r#"<tspan stroke="{ink}" stroke-width="0.5">−</tspan>"#),
        );
        write!(
            svg,
            r#"<text x="68" y="{}" text-anchor="end">{label}</text>"#,
            y(tick) + 6.0
        )
        .unwrap();
    }
    write!(
        svg,
        r##"</g>
<text x="284" y="433">Start</text>
</g>
<g fill="{gray}" text-anchor="end">
<text x="854" y="{}">Feasible at or below this line</text>
<path d="M222 394H284 M234 394V{limit_y}" stroke="{gray}" stroke-width="1.8"/>
<path transform="translate(234 {limit_y})" d="M0 0L-5 12H5Z"/>
<path transform="translate(234 394)" d="M0 0L-5 -12H5Z"/>
<text x="216" y="{}">Slack {LIMIT}</text>
</g>
<text x="100" y="144">Zoutendijk omits the limit when
<tspan x="100" dy="27">choosing d because the slack</tspan>
<tspan x="100" dy="27">exceeds ε = {epsilon}.</tspan></text>
<text x="100" y="522">Topkis-Veinott uses the slack
<tspan x="100" dy="27">to choose d and turns toward</tspan>
<tspan x="100" dy="27">the feasible interior.</tspan></text>"##,
        limit_y - 15.0,
        y(LIMIT / 2.0) + 6.0
    )
    .unwrap();

    for (step, color) in [(zoutendijk, &purple), (topkis, &blue)] {
        let (u, v) = (x(step.point[0]), y(step.point[1]));
        let d = &step.search.direction;
        let angle = (-d[1]).atan2(d[0]).to_degrees();
        if step.search.step_size < 1.0 {
            let (dx, dy) = (x(d[0]), y(d[1]));
            let length = (dx - u).hypot(dy - v);
            write!(svg, r#"<path transform="translate({u} {v}) rotate({angle})" d="M14 0H{}" stroke="{color}" stroke-width="3.5" stroke-dasharray="10 7"/>
<path transform="translate({dx} {dy}) rotate({angle})" d="M0 0L-18 -7V7Z" fill="{color}"/>"#, length - 10.0).unwrap();
        }
        write!(
            svg,
            r#"<path d="M284 394L{u} {v}" stroke="{color}" stroke-width="4"/>
<path transform="translate({u} {v}) rotate({angle})" d="M-9 0L-28 -8V8Z" fill="{color}"/>
<circle cx="{u}" cy="{v}" r="8" fill="{color}" stroke="white" stroke-width="2"/>"#
        )
        .unwrap();
    }
    let z = &zoutendijk.search;
    let t = &topkis.search;
    write!(svg, r#"<circle cx="284" cy="394" r="7" fill="{ink}" stroke="white" stroke-width="2"/>
<g fill="{purple}">
<text x="568" y="136">Zoutendijk direction
<tspan x="568" dy="27">d = ({:.0}, {:.0})</tspan></text>
<text x="373" y="361">Accepted after two halvings, α = {}
<tspan x="373" dy="27">Objective decrease {:.3}</tspan></text>
</g>
<text x="568" y="488" fill="{blue_text}">Topkis-Veinott direction
<tspan x="568" dy="27">d = ({:.0}, <tspan stroke="{blue_text}" stroke-width="0.65">−</tspan>{:.1})</tspan>
<tspan x="568" dy="31">Full step accepted, α = {}</tspan>
<tspan x="568" dy="27">Objective decrease {:.3}</tspan></text>
</g></svg>"#, z.direction[0], z.direction[1], z.step_size, zoutendijk.decrease,
        t.direction[0], -t.direction[1], t.step_size, topkis.decrease).unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
