//! See how a finer mesh lets orthogonal mesh adaptive direct search (OrthoMADS) turn.
//!
//! The objective is `f(x, y) = |3x - 4y| + (x - 4)^2 / 4`. For each x, the
//! valley floor is at y = 3x/4. Both terms vanish at (4, 3). The search starts
//! at (0, 0), where any change in just one coordinate raises the objective.
//!
//! The mesh sets the spacing between possible trial points. The frame limits how
//! far a trial can move. After a failed poll the mesh shrinks faster than the frame.
//! More grid points fit inside the frame, so the solver can try more angles.
//! An integer vector q defines two orthogonal directions through the columns
//! of (q dot q) I - 2 q q^T. Both signs of each column enter the poll.
//! Poll 4 uses a step of four mesh intervals across and three up. The other
//! three steps have the same length and differ by right angles.
//!
//! The solver records both sizes as fractions of the bound width.
//! The view in decision.svg uses design coordinates.
//! The second panel doubles the magnification to show its finer mesh.
//! See [pattern search](mod@designopt_point::pattern_search) for the direction construction.
//!
//! Express the fourth poll in mesh units. Which two directions have zero dot product?
//! Run `cargo run -p designopt-examples --bin mesh_adaptive_search` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, BLUE, FONT_FAMILY, GOOD_COLOR, PURPLE, darker_color};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::{
    PatternSearchIteration, PatternSearchOptions, PatternSearchPoll, PointBounds, pattern_search,
};
use ndarray::{ArrayView1, array};

/// Evaluate the valley objective in design coordinates.
fn objective(p: ArrayView1<'_, f64>) -> f64 {
    (3.0 * p[0] - 4.0 * p[1]).abs() + (p[0] - 4.0).powi(2) / 4.0
}

/// Check the failed axis poll and the next step against the analytic minimum.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Compare two consecutive OrthoMADS polls at the origin.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-128., -128.], array![128., 128.])?;
    let width = bounds.lengths()[0];
    let origin = array![0., 0.];
    let result = pattern_search(
        &mut |p: ArrayView1<'_, f64>| Ok(objective(p)),
        origin.view(),
        &bounds.finite_box()?,
        &PatternSearchOptions {
            poll: PatternSearchPoll::Orthomads,
            initial_mesh_size: 0.25,
            complete_poll: true,
            ..Default::default()
        },
        None,
    )?;

    explain_steps(&out, width, &origin, &result)?;

    show_path(
        &out,
        "OrthoMADS",
        &result.trajectory(),
        &bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    width: f64,
    origin: &ndarray::Array1<f64>,
    result: &designopt_point::pattern_search::PatternSearchResult,
) -> Result<()> {
    let [_, _, before, after, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(format!(
            "Expected at least four polls. {}",
            result.message
        )));
    };
    if result.history[..3]
        .iter()
        .any(|poll| poll.accepted || poll.point != origin)
        || before.poll_evaluations.iter().any(|trial| {
            trial.point[0] * trial.point[1] != 0.0
                || trial.objective_value <= before.objective_value
        })
    {
        return Err(DesignOptError::Numerical(
            "The first three polls must keep the origin. Each axis trial in poll three must increase the objective.".into(),
        ));
    }
    // With q = (1, 2), take the negative second column of (q dot q) I - 2 q q^T.
    let q = array![1.0_f64, 2.];
    let direction = 2. * q[1] * &q - q.dot(&q) * array![0., 1.];
    let predicted = direction * (width * 0.25 / 4_f64.powi(3));
    say!(
        out,
        "Predicted valley step after three refinements {predicted}."
    );
    if !(before.frame_size == 2.0 * after.frame_size
        && before.mesh_size == 4.0 * after.mesh_size
        && width * after.mesh_size == 1.0
        && after.starting_point == origin
        && after.point == predicted
        && after.point == array![4., 3.]
        && after.poll_evaluations.iter().any(|trial| {
            trial.accepted && trial.point == after.point && trial.objective_value == 0.0
        })
        && result.success
        && result.point == after.point)
    {
        return Err(DesignOptError::Numerical(format!(
            "The refined fourth poll must reach the minimum at (4, 3). {}",
            result.message
        )));
    }

    say!(
        out,
        "The search starts at the origin with f = {}.",
        before.objective_value
    );
    for poll in [before, after] {
        let trials = &poll.poll_evaluations;
        if !poll.poll_complete || trials.len() != 4 {
            return Err(DesignOptError::Numerical(
                "Each plotted poll needs four evaluated directions.".into(),
            ));
        }
        let best = trials
            .iter()
            .min_by(|a, b| a.objective_value.total_cmp(&b.objective_value))
            .expect("four trials");
        say!(
            out,
            "Poll {} has frame radius {} and mesh spacing {} in design coordinates.",
            poll.iteration,
            width * poll.frame_size,
            width * poll.mesh_size
        );
        say!(
            out,
            "The best trial at {} gives f = {}. The center after the poll is {}.",
            best.point,
            best.objective_value,
            poll.point
        );
    }
    say!(
        out,
        "The solver returns {} after {} polls.",
        result.point,
        result.n_iterations
    );
    out.write_svg("decision.svg", &comparison(before, after, width))?;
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

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Draw a recorded poll at the origin. Both axes use the same scale within each panel.
fn panel(svg: &mut String, poll: &PatternSearchIteration, width: f64, center: f64, heading: &str) {
    let radius = width * poll.frame_size;
    let spacing = width * poll.mesh_size;
    let scale = 180.0 / radius;
    let blue = hex(BLUE);
    let purple = hex(PURPLE);
    let tick_label = |value: f64| {
        value.to_string().replace(
            '-',
            r##"<tspan stroke="#354861" stroke-width="0.65">−</tspan>"##,
        )
    };
    write!(
        svg,
        r##"<g transform="translate({center} 340)">
<text y="-240" font-size="20">Poll {} {heading}</text>
<text x="-14" y="-211" text-anchor="end" fill="#28537c">Frame radius {radius}</text>
<text x="14" y="-211" text-anchor="start">Mesh spacing {spacing}</text>
<circle r="180" fill="#eff6fc"/>"##,
        poll.iteration
    )
    .unwrap();

    // The grid and circle show the possible steps. Only marked points were evaluated.
    let intervals = (radius / spacing).round() as i32;
    for i in -intervals..=intervals {
        let offset = f64::from(i) * spacing * scale;
        write!(svg,r##"<path d="M{offset} -180V180 M-180 {offset}H180" stroke="#cad7e4" stroke-width="1"/>"##).unwrap();
    }
    write!(
        svg,
        r##"<circle r="180" fill="none" stroke="{blue}" stroke-width="2.6"/>
<path d="M-180 135L180 -135" stroke="{purple}" stroke-width="2.8" stroke-dasharray="9 6"/>
<g fill="#354861" font-size="17">"##
    )
    .unwrap();
    for i in -2..=2 {
        let label = tick_label(f64::from(i) * radius / 2.0);
        write!(
            svg,
            r#"<text x="{}" y="208">{label}</text>
<text x="-198" text-anchor="end" y="{}">{label}</text>"#,
            90 * i,
            6 - 90 * i
        )
        .unwrap();
    }
    svg.push_str(
        r#"</g><g font-size="20">
<text y="233">x</text><text x="-244" y="6">y</text></g>"#,
    );

    let halo =
        r#"stroke="white" stroke-width="4" stroke-linejoin="round" paint-order="stroke fill""#;
    for trial in &poll.poll_evaluations {
        let x = trial.point[0] * scale;
        let y = -trial.point[1] * scale;
        let symbol = if trial.accepted {
            "accepted"
        } else {
            "rejected"
        };
        // Label the horizontal trials above the axis. Keep the others clear of the valley.
        let (tx, ty) = if y == 0.0 {
            (x, -18.0)
        } else {
            (x * 0.85, y + y.signum() * 27.0 + 6.0)
        };
        write!(
            svg,
            r##"<path d="M0 0L{x} {y}" stroke="#12283d" stroke-width="2.8"/>
<use href="#{symbol}" x="{x}" y="{y}"/>
<text x="{tx}" y="{ty}" {halo}>f <tspan stroke="#12283d" stroke-width="0.65">=</tspan> {}</text>"##,
            trial.objective_value
        )
        .unwrap();
    }
    let (label_x, label_y) = if poll.accepted { (-23, 6) } else { (58, 31) };
    write!(
        svg,
        r##"<use href="#center"/>
<text x="{label_x}" y="{label_y}" text-anchor="end" {halo}>f <tspan stroke="#12283d" stroke-width="0.65">=</tspan> {}</text></g>"##,
        objective(poll.starting_point.view())
    )
    .unwrap();
}

/// Compare the two frames at equal screen size. The dashed line is the analytic valley floor.
fn comparison(
    before: &PatternSearchIteration,
    after: &PatternSearchIteration,
    width: f64,
) -> SvgPlot {
    let green = hex(GOOD_COLOR);
    let red = hex(darker_color(BAD_COLOR, 0.75));
    let purple = hex(PURPLE);
    let title = "A finer mesh lets OrthoMADS follow the valley";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="960" height="660" viewBox="0 0 960 660">
<title>{title}</title>
<desc>Four axis trials raise the objective. After refinement, a diagonal trial along the valley floor lowers it from four to zero.</desc>
<rect width="960" height="660" fill="white"/>
<defs>
<circle id="center" r="7" fill="#12283d" stroke="white" stroke-width="2"/>
<path id="accepted" d="M0 -11L11 0L0 11L-11 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<path id="rejected" d="M-6 -6L6 6M-6 6L6 -6" stroke="{red}" stroke-width="5" stroke-linecap="round"/>
</defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="#12283d" font-size="18">
<text x="480" y="33" font-size="26">{title}</text>
<text x="480" y="62" font-size="19" fill="#354861">The frame radius halves. The mesh spacing falls to one quarter.</text>"##
    );
    panel(
        &mut svg,
        before,
        width,
        260.0,
        "finds no improvement along the axes",
    );
    panel(
        &mut svg,
        after,
        width,
        730.0,
        r##"reaches the minimum (2<tspan stroke="#12283d" stroke-width="0.65">×</tspan> zoom)"##,
    );
    let minus = r##"<tspan stroke="#12283d" stroke-width="0.65">−</tspan>"##;
    write!(svg,r##"<g text-anchor="start" transform="translate(0 600)">
<use href="#center" x="125"/><text x="143" y="6">Center</text>
<use href="#rejected" x="255"/><text x="273" y="6">Rejected trial</text>
<use href="#accepted" x="430"/><text x="449" y="6">Accepted trial</text>
<path d="M615 0H654" stroke="{purple}" stroke-width="2.8" stroke-dasharray="9 6"/>
<text x="665" y="6">Valley floor y = 3x/4</text>
</g>
<text x="480" y="640" font-size="19">f(x, y) = |3x {minus} 4y| <tspan stroke="#12283d" stroke-width="0.65">+</tspan> (x {minus} 4)<tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> / 4. Both terms vanish at (4, 3).</tspan></text>
</g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: before.poll_evaluations.len() + after.poll_evaluations.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
