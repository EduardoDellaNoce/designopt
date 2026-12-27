//! Find the smallest circle that covers three points.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin conic_interior_point`.
//! Add `-- --no-show` to save the figures without opening them.
//! Add `-- --diagnostics` to stop a second run after the first predictor-corrector pair.
//! How much does that trial circle miss by? Compare the final circle in `decision.svg`.
//!
//! A second-order cone requires its first coordinate to equal or exceed
//! the Euclidean norm of the remaining coordinates. For each point `(a, b)`,
//! the vector `(r, x - a, y - b)` must belong to this cone. This puts the
//! point inside or on the circle with center `(x, y)` and radius `r`.
//! The interior-point method finds a feasible radius and a dual lower bound.
//! Their gap limits the possible improvement. See [`designopt_point::conic_interior_point`].
//!
//! Reflection about `x = 3` swaps A and B and fixes C. Moving the center
//! onto this line reduces the greatest distance. Between heights 0 and 4,
//! the distance to C decreases while the distances to A and B increase.
//! They meet at `9 + y² = (4 - y)²`, so `y = 7/8` and `r = 25/8`.
//!
//! The predictor estimates how close a step comes to the cone boundary.
//! The corrector adjusts that direction. Internal slack blocks stay inside
//! the cones, but the trial circle can still miss a point.
//! In `constraints.svg`, the largest positive distance minus the radius
//! measures how far a point still lies outside the circle. Zero means
//! the circle covers all three points. The dual bound checks optimality.
//!
//! To verify a lower bound, take multiplier blocks z in the same cones as the slacks.
//! Each dot product of a block with its slack is nonnegative by the Cauchy-Schwarz inequality.
//! The vector h stacks (0, -a, -b) for the three points. When the blocks sum to (1, 0, 0),
//! the products sum to r + h · z. Thus every feasible radius is at least -h · z.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_constraint_replay};
use designopt_examples::progress_views::ConstraintReplay;
use designopt_examples::{RunOptions, say};
use designopt_plotting::style::{BLUE, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_plotting::{ConstraintRecord, SvgPlot};
use designopt_point::conic_interior_point::{
    ConicInteriorPointOptions, ConicProgrammingResult, solve_conic_program,
};
use designopt_point::conic_program::{ConicProgram, SecondOrderCone};
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};

const POINTS: [(f64, f64); 3] = [(0., 0.), (6., 0.), (3., 4.)];

fn residuals(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    let uncovered = POINTS.map(|(a, b)| (p[1] - a).hypot(p[2] - b) - p[0]);
    ConstraintResiduals::new(Array1::from_iter(uncovered), array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Find the smallest circle covering three points.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    // Each block of h - G [r, x, y] gives [r, x - a, y - b].
    let program = ConicProgram::new(
        array![1., 0., 0.],
        Array2::zeros((0, 3)),
        Array1::zeros(0),
        Array2::from_shape_fn((9, 3), |(i, j)| -f64::from(i % 3 == j)),
        Array1::from_iter(POINTS.iter().flat_map(|&(a, b)| [0., -a, -b])),
        vec![SecondOrderCone::new(3)?.into(); POINTS.len()],
    )?;
    // Integer numerators in units of 1/64 give an exact witness.
    let z = array![[25., -24., -7.], [25., 24., -7.], [14., 0., 14.]];
    let bound = -program.h().iter().zip(&z).map(|(h, v)| h * v).sum::<f64>() / 64.;
    if z.rows()
        .into_iter()
        .any(|b| b[0] < 0. || b[0] * b[0] != b[1] * b[1] + b[2] * b[2])
        || z.sum_axis(ndarray::Axis(0)) != array![64., 0., 0.]
        || bound != 25. / 8.
    {
        return Err(DesignOptError::Numerical(
            "The cone multipliers must balance and give a lower bound of 25/8.".into(),
        ));
    }
    say!(out, "The three multiplier blocks give radius >= {bound}.");
    let result = solve_conic_program(&program, &Default::default())?;
    explain_steps(&out, &program, &result)?;

    let path = recorded_path(
        result.initial_point.view(),
        Some(result.initial_objective_value),
        result
            .history
            .iter()
            .map(|step| (step.iteration, step.point.view(), step.objective_value)),
    );
    let mut records = Vec::new();
    for (path_row, p) in path.points.rows().into_iter().enumerate() {
        let violation = residuals(p)?.violation();
        if path_row > 0 && (violation - result.history[path_row - 1].primal_residual).abs() > 1e-10
        {
            return Err(DesignOptError::Numerical(
                "Each primal residual must match the largest uncovered distance.".into(),
            ));
        }
        records.push(ConstraintRecord {
            path_row,
            violation,
            feasible: violation == 0.,
        });
    }
    if records[0].feasible
        || records[1].feasible
        || !records
            .last()
            .is_some_and(|r| r.feasible == result.feasible)
        || path.points.row(result.history.len()) != result.point
    {
        return Err(DesignOptError::Numerical(
            "The first trial must miss a point and the certified circle must cover all three."
                .into(),
        ));
    }
    let replay = ConstraintReplay {
        iterations: path.iterations.iter().map(|&k| k as usize).collect(),
        objective: path.points.column(0).to_vec(),
        path: path.points,
        records,
        tolerance: Some(0.),
    };
    show_constraint_replay(
        &out,
        "Conic interior point",
        &replay,
        &PointBounds::unbounded(3)?,
        |p| p[0],
        residuals,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    program: &ConicProgram,
    result: &ConicProgrammingResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing first step.".into()))?;
    let missed = residuals(first.point.view())?.violation();
    say!(
        out,
        "First step length {:.5}. Largest uncovered distance {missed:.6}. Recorded residual {:.6}.",
        first.step_length,
        first.primal_residual
    );
    let (radius, x, y) = (result.point[0], result.point[1], result.point[2]);
    let distances = POINTS.map(|(a, b)| (x - a).hypot(y - b));
    let (Some(lower), Some(gap)) = (result.dual_lower_bound, result.duality_gap) else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let upper = result.objective_value;
    if !(result.status == OptimizationStatus::Optimal
        && result.feasible
        && lower <= 25. / 8.
        && 25. / 8. <= upper
        && (0.0..1e-8).contains(&gap)
        && (radius - 25. / 8.).abs() <= 1e-8
        && (x - 3.).abs() <= 1e-8
        && (y - 7. / 8.).abs() <= 1e-8
        && distances.iter().all(|d| (d - radius).abs() <= 1e-8))
    {
        return Err(DesignOptError::Numerical(
            "The solver must certify radius 25/8 at center (3, 7/8).".into(),
        ));
    }
    say!(
        out,
        "The center is ({x:.6}, {y:.6}). The radius is {radius:.6}."
    );
    for (name, distance) in "ABC".chars().zip(distances) {
        say!(out, "Distance to {name} = {distance:.6}.");
    }
    say!(
        out,
        "{} after {} steps. The solver verified both bounds.",
        result.status.as_str(),
        result.n_iterations
    );
    say!(out, "{lower:.17} <= minimum radius <= {upper:.17}.");
    say!(
        out,
        "The duality gap is {gap:.2e}. The geometric check gives 25/8."
    );
    if out.diagnostics() {
        let short = solve_conic_program(
            program,
            &ConicInteriorPointOptions {
                max_iterations: 1,
                ..Default::default()
            },
        )?;
        say!(
            out,
            "After one step the solver reports {} at {}. Feasible {}   dual lower bound {:?}.",
            short.status.as_str(),
            short.point,
            short.feasible,
            short.dual_lower_bound
        );
        if short.feasible
            || short.duality_gap.is_some()
            || short.status != OptimizationStatus::MaxIterations
        {
            return Err(DesignOptError::Numerical(
                "A circle missing a point cannot certify the minimum radius.".into(),
            ));
        }
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &circle_svg(result, distances, gap))?;
    }
    Ok(())
}

/// Compare the solved circle with the maximum of the two distance curves.
fn circle_svg(result: &ConicProgrammingResult, distances: [f64; 3], gap: f64) -> SvgPlot {
    let (radius, x, y) = (result.point[0], result.point[1], result.point[2]);
    let ink = "#12283d";
    let gray = "#42566e";
    let purple = "#833978";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(BLUE, 0.85));
    let green = hex(darker_color(GOOD_COLOR, 0.7));
    let title = "How small can a circle covering three points be?";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1320" height="760" viewBox="0 0 1320 760">
<title>{title}</title>
<desc>The circle touches A, B and C. At height {y:.3}, the decreasing distance to C meets the increasing distance to A and B. The minimum radius is {radius:.3}.</desc>
<defs><path id="minimum" d="M0 -12L12 0L0 12L-12 0Z" fill="{green}" stroke="white" stroke-width="2"/></defs>
<rect width="1320" height="760" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="660" y="48" font-size="31">{title}</text>
<g fill="{gray}" font-size="22">
<text x="864" y="102" text-anchor="end">Minimize <tspan font-style="italic">r</tspan>.<tspan dx="22">Each point (</tspan><tspan font-style="italic">a</tspan>, <tspan font-style="italic">b</tspan>) gives one second-order cone constraint</text>
<path d="M875 95l3 -3 5 15 10 -31H1090M1111 89l-13 6 13 6M1098 105h13" fill="none" stroke="{gray}" stroke-width="1.2"/>
<text x="992" y="102">(<tspan font-style="italic">x</tspan> − <tspan font-style="italic">a</tspan>)<tspan dy="-9" font-size="15">2</tspan><tspan dy="9"> + (</tspan><tspan font-style="italic">y</tspan> − <tspan font-style="italic">b</tspan>)<tspan dy="-9" font-size="15">2</tspan></text>
<text x="1129" y="102"><tspan font-style="italic">r</tspan>.</text>
</g>
<g font-size="24">
<text x="313" y="164">Symmetry puts the center at <tspan font-style="italic">x</tspan> = 3</text>
<text x="997" y="164">Cone boundaries in the slice at <tspan font-style="italic">x</tspan> = 3</text>
</g>"##
    );

    // One scale for both coordinates keeps all distances in proportion.
    let scale = 57.4;
    let px = |a: f64| 141. + scale * a;
    let py = |b: f64| 461. - scale * b;
    let (cx, cy) = (px(x), py(y));
    write!(
        svg,
        r##"<circle cx="{cx}" cy="{cy}" r="{}" fill="#f2f7fb" stroke="{ink}" stroke-width="2.8"/>
<path d="M141 461H{}" stroke="#899bad" stroke-width="1.9"/>
<path d="M{cx} 461V{cy}" stroke="{gray}" stroke-width="2"/>
<g fill="{gray}">
<text x="313" y="485"><tspan font-style="italic">y</tspan> = 0</text>
<text x="322" y="447" text-anchor="start">{y:.3}</text>
</g>"##,
        scale * radius,
        px(6.)
    )
    .unwrap();
    let labels = [
        ("A", 122, 472, "end", 227, 414),
        ("B", 504, 472, "start", 399, 414),
        ("C", 313, 215, "middle", 353, 325),
    ];
    for (((a, b), distance), (name, tx, ty, anchor, dx, dy)) in
        POINTS.into_iter().zip(distances).zip(labels)
    {
        let (color, dash) = if name == "C" {
            (purple, "13 6.7")
        } else {
            (blue.as_str(), "none")
        };
        let (ax, ay) = (px(a), py(b));
        write!(
            svg,
            r#"<g fill="{color}">
<path d="M{cx} {cy}L{ax} {ay}" stroke="{color}" stroke-width="3.6" stroke-dasharray="{dash}" stroke-dashoffset="4"/>
<circle cx="{ax}" cy="{ay}" r="9" stroke="white" stroke-width="2"/>
<text x="{tx}" y="{ty}" text-anchor="{anchor}">{name} ({a}, {b})</text>
<text x="{dx}" y="{dy}">{distance:.3}</text>
</g>"#
        )
        .unwrap();
    }
    write!(svg, r##"<use xlink:href="#minimum" x="{cx}" y="{cy}"/>
<g fill="{green}" text-anchor="end">
<text x="296" y="337">Center</text>
<text x="296" y="359">({x:.0}, {y:.3})</text>
<path d="M279 370L305 402" stroke="{green}" stroke-width="1.8"/>
</g>
<text transform="translate(677 380) rotate(-90)" font-size="21">Radius <tspan font-style="italic">r</tspan></text>
<text x="997" y="622" font-size="21">Center height <tspan font-style="italic">y</tspan></text>
<g fill="{gray}">"##).unwrap();

    let height = |t: f64| 726. + 270.5 * t;
    let level = |r: f64| 569. - 184. * (r - 2.);
    for t in [0., 0.5, 1., 1.5, 2.] {
        let r = t + 2.;
        write!(
            svg,
            r##"<path d="M726 {}H1267" stroke="#d4dee8" stroke-width="1.4"/>
<text x="716" y="{}" text-anchor="end">{r}</text>
<text x="{}" y="598">{t}</text>"##,
            level(r),
            level(r) + 7.,
            height(t)
        )
        .unwrap();
    }

    // Shade the radii that meet both distance requirements at each height.
    let mut base = String::new();
    let mut cover = String::from("M726 182");
    for i in 0..=320 {
        let t = f64::from(i) / 160.;
        let distance = t.hypot(3.);
        let command = if i == 0 { 'M' } else { 'L' };
        write!(base, "{command}{:.2} {:.2}", height(t), level(distance)).unwrap();
        write!(
            cover,
            "L{:.2} {:.2}",
            height(t),
            level(distance.max(4. - t))
        )
        .unwrap();
    }
    let (mx, my) = (height(y), level(radius));
    write!(svg, r##"</g>
<path d="{cover}V182Z" fill="#e0f2eb"/>
<g fill="none" stroke-width="3.6">
<path d="{base}" stroke="{blue}"/>
<path d="M726 201L1267 569" stroke="{purple}" stroke-dasharray="13 6" stroke-dashoffset="5"/>
</g>
<text x="1031" y="234" fill="{green}">Covers all three points</text>
<text x="737" y="330" text-anchor="start" fill="{purple}">For C, <tspan font-style="italic">r</tspan> = 4 − <tspan font-style="italic">y</tspan></text>
<g fill="{blue}">
<text x="1172" y="373" text-anchor="end">For A and B, <tspan font-style="italic">r</tspan> =</text>
<path d="M1180 367l3 -3 5 13 9 -28H1259" fill="none" stroke="{blue}" stroke-width="1.2"/>
<text x="1228" y="373">9 + <tspan font-style="italic">y</tspan><tspan dy="-8" font-size="14">2</tspan></text>
</g>
<path d="M726 {my}H{mx}V569" stroke="{green}" stroke-dasharray="3 4" stroke-width="2.3" fill="none"/>
<use xlink:href="#minimum" x="{mx}" y="{my}"/>
<path d="M860 482L953 373l-9 4m9 -4l-3 10" stroke="{green}" stroke-width="2" fill="none"/>
<g fill="{green}">
<text x="837" y="504">Minimum</text>
<text x="837" y="526"><tspan font-style="italic">y</tspan> = {y:.3},<tspan dx="10" font-style="italic">r</tspan> = {radius:.3}</text>
</g>
<text x="660" y="682" font-size="21">The farthest point sets the radius. On <tspan font-style="italic">x</tspan> = 3, the distances to A and B match. At the minimum, all three distances match.</text>"##).unwrap();

    let scientific = format!("{gap:.1e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    write!(svg, r#"<text x="660" y="727" fill="{gray}">After {} interior-point steps, the verified lower and upper bounds on the minimum radius differ by {mantissa} × 10<tspan dy="-8" font-size="14">{}</tspan><tspan dy="8">.</tspan></text>
</g></svg>"#, result.n_iterations, exponent.replace('-', "−")).unwrap();
    SvgPlot {
        svg,
        plotted: POINTS.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
