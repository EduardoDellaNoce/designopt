//! See how constrained optimization by linear approximations (COBYLA) chooses a trial.
//!
//! Minimize y subject to x <= 2 in a square with sides from 0 to 10.
//! The objective and constraint are affine, so the interpolation models are exact.
//! The initial design (5, 5) violates the constraint by 3. The other two initial
//! samples are (10, 5) and (5, 10). Neither improves the merit.
//! The horizontal sample raises only the constraint residual by 5.
//! The vertical sample raises only the cost by 5. Dividing by the spacing
//! gives slopes (1, 0) for the residual and (0, 1) for the cost.
//!
//! The trust region is a disk of radius 5 about the initial design.
//! The smallest possible violation in the disk is zero. Every point in its
//! shaded cap attains this value. Among those points, COBYLA selects the one
//! with the lowest y. Moving at least 3 units left leaves at most 4 units
//! of downward movement. The two legs in decision.svg explain one trial.
//! The solver evaluates only their combined displacement.
//!
//! The first trial minimizes y in the cap. The full square allows a lower
//! value. All points with y = 0 and 0 <= x <= 2 are global minimizers.
//!
//! Inspect the updated simplex. Which sample did the trial replace?
//! How far could the solver move down with a radius of only 3?
//! Run `cargo run -p designopt-examples --bin cobyla` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constraint_replay;
use designopt_examples::progress_views::ConstraintReplay;
use designopt_examples::{RunOptions, say};
use designopt_plotting::ConstraintRecord;
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::cobyla::{CobylaIteration, CobylaOptions, cobyla};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use ndarray::{ArrayView1, array};

fn residuals(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p[0] - 2.], array![])
}

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    p[1]
}

/// Predict the first feasible trial and solve over the full square.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Inspect one two-stage COBYLA step from an infeasible start.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let mut limit = residuals;
    let mut limits = NonlinearConstraints::with_optional_tolerances(&mut limit, None, None)?;
    let bounds = PointBounds::new(array![0.0, 0.0], array![10.0, 10.0])?;
    let mut problem = PointProblem::new(&mut cost, bounds.clone(), array![5.0, 5.0].view());
    problem.constraints = Some(&mut limits);
    let options = CobylaOptions {
        initial_radius: 5.0,
        retain_simplex: true,
        ..Default::default()
    };
    let result = cobyla(&mut problem, &options, None)?;
    explain_steps(&out, &options, &result)?;

    if out.folder().is_some() {
        let path = result.trajectory();
        let initial = residuals(result.initial_point.view())?;
        let mut records = Vec::new();
        // The trajectory stores the designs. Residuals belong to the interpolation records.
        for (path_row, row) in std::iter::once(Some(&initial))
            .chain(result.history.iter().map(|s| s.constraints.as_ref()))
            .enumerate()
        {
            let row = row.ok_or_else(|| {
                DesignOptError::Numerical("Missing constraint observation.".into())
            })?;
            records.push(ConstraintRecord {
                path_row,
                violation: row.violation(),
                feasible: row.feasible(&limits.tolerances)?,
            });
        }
        let replay = ConstraintReplay {
            path: path.points,
            iterations: path.iterations.iter().map(|&k| k as usize).collect(),
            objective: path
                .objective_values
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
            records,
            tolerance: Some(limits.tolerances.inequality[0]),
        };
        show_constraint_replay(&out, "COBYLA", &replay, &bounds, objective, residuals)?;
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &CobylaOptions,
    result: &designopt_point::interpolation::InterpolationResult<CobylaIteration>,
) -> Result<()> {
    let Some(step) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let start = &result.initial_point;
    let residual = step
        .constraints
        .as_ref()
        .expect("observed constraint")
        .inequality[0];
    let simplex = step.simplex.as_ref().expect("retained simplex");
    let distance = (start[0] - step.point[0]).hypot(start[1] - step.point[1]);
    let left = start[0] - 2.;
    let down = (options.initial_radius.powi(2) - left.powi(2)).sqrt();
    say!(
        out,
        "Move {left} left. This leaves {down} units of downward reach."
    );
    let expected = [[2.0, 1.0], [5.0, 10.0], [10.0, 5.0]];
    if !(result.success
        && (0.0..=2.0 + 1e-8).contains(&result.point[0])
        && result.point[1].abs() < 1e-8
        && result.feasible == Some(true)
        && step.step_type == "trust"
        && step.accepted
        && (step.point[0] - 2.0).abs() < 1e-12
        && (step.point[1] - (start[1] - down)).abs() < 1e-12
        && (step.objective_value - 1.0).abs() < 1e-12
        && (distance - step.radius).abs() < 1e-12
        && residual.abs() < 1e-12
        && simplex.dim() == (3, 2)
        && expected.iter().all(|&[x, y]| {
            simplex
                .rows()
                .into_iter()
                .any(|row| (row[0] - x).abs() < 1e-12 && (row[1] - y).abs() < 1e-12)
        }))
    {
        return Err(DesignOptError::Numerical(
            "The single trial must reach the lowest point of the feasible cap.".into(),
        ));
    }
    say!(
        out,
        "Start at ({}, {}) with trust radius {}.",
        start[0],
        start[1],
        step.radius
    );
    say!(
        out,
        "Accepted ({}, {}) with cost {}.",
        step.point[0],
        step.point[1],
        step.objective_value
    );
    say!(out, "Constraint residual {residual}.");
    say!(
        out,
        "Updated simplex {simplex}. Final design {}. Minimum y = 0.",
        result.point
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &trial_svg(start.view(), step))?;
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

/// Show the feasible cap and the two coordinate changes of the accepted trial.
fn trial_svg(start: ArrayView1<'_, f64>, step: &CobylaIteration) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#475e72";
    let blue = "#205d94";
    let purple = "#902563";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "How COBYLA chooses a step in two stages";
    let (x0, y0) = (start[0], start[1]);
    let (x, y) = (step.point[0], step.point[1]);
    let (left, down) = (x0 - x, y0 - y);
    let radius = step.radius;
    let cost = step.objective_value;

    // Equal scales keep the trust region circular.
    let scale = 43.0;
    let horizontal = |v: f64| 125.0 + scale * v;
    let vertical = |v: f64| 584.0 - scale * v;
    let (cx, cy) = (horizontal(x0), vertical(y0));
    let (ax, ay) = (horizontal(x), vertical(y));
    let disk = scale * radius;
    let angle = -down.atan2(left).to_degrees();
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680" viewBox="0 0 1200 680">
<title>{title}</title>
<desc>The trust region is a disk centered at ({x0:.0}, {y0:.0}). Its striped cap satisfies the constraint. COBYLA accepts the lowest point ({x:.0}, {y:.0}) in that cap.</desc>
<defs>
<pattern id="stripes" width="13" height="13" patternUnits="userSpaceOnUse">
<rect width="13" height="13" fill="#e1f3eb"/>
<path d="M-2 2L2 -2M0 13L13 0M11 15L15 11" stroke="#488165" stroke-width="1.5"/>
</pattern>
<clipPath id="disk"><circle cx="{cx}" cy="{cy}" r="{disk}"/></clipPath>
</defs>
<rect width="1200" height="680" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="600" y="46" font-size="31">{title}</text>
<text x="600" y="93" fill="{gray}" font-size="21">Minimize the cost <tspan font-style="italic">y</tspan> with <tspan font-style="italic">x</tspan> at most {x:.0} inside a trust region of radius {radius:.0}.</text>
<path d="M125 154V584H555" fill="none" stroke="#92a4b7" stroke-width="1.2"/>
<g fill="{gray}">"##
    );
    for tick in [0.0, x, x0, 10.0] {
        write!(
            svg,
            r#"<text x="{}" y="623">{tick:.0}</text>"#,
            horizontal(tick)
        )
        .unwrap();
    }
    for tick in [0.0, y, y0, 10.0] {
        write!(
            svg,
            r#"<text x="99" y="{}" text-anchor="end">{tick:.0}</text>"#,
            vertical(tick) + 6.0
        )
        .unwrap();
    }
    write!(
        svg,
        r##"</g>
<text x="{cx}" y="654" font-style="italic" font-size="23">x</text>
<text x="57" y="375" font-style="italic" font-size="23">y</text>
<rect x="0" y="0" width="{ax}" height="680" clip-path="url(#disk)" fill="url(#stripes)"/>
<circle cx="{cx}" cy="{cy}" r="{disk}" fill="none" stroke="{gray}" stroke-width="3"/>
<text x="349" y="234" fill="{gray}">Trust region</text>
<path d="M{ax} 154V584" stroke="{blue}" stroke-width="2.4" stroke-dasharray="9 5" stroke-dashoffset="3"/>
<text transform="translate({ax} 178)" x="-11" fill="{blue}" text-anchor="end"><tspan font-style="italic">x</tspan> = {x:.0}</text>
<path d="M125 {ay}H{ax}" stroke="{gray}" stroke-width="2" stroke-dasharray="3 4"/>
<path d="M{cx} {cy}L{ax} {ay}" stroke="{ink}" stroke-width="2.5" stroke-dasharray="12 7" stroke-dashoffset="13"/>
<text transform="translate(317 469) rotate({angle})">Step length {radius:.0}</text>
<g fill="{blue}">
<path d="M{cx} {cy}H{}" stroke="{blue}" stroke-width="3.6"/>
<path transform="translate({ax} {cy})" d="M7 0L22 -8V8Z"/>
<text x="{}" y="{}">{left:.0} left</text>
<circle cx="{cx}" cy="{cy}" r="8" stroke="white" stroke-width="2"/>
<text transform="translate({cx} {cy})" x="19" y="-1" text-anchor="start">Start ({x0:.0}, {y0:.0})</text>
</g>
<g fill="{purple}">
<path d="M{ax} {cy}V{}" stroke="{purple}" stroke-width="3.6"/>
<path transform="translate({ax} {ay})" d="M0 -15L-8 -30H8Z"/>
<text transform="translate({ax} {cy})" x="15" y="33" text-anchor="start">{down:.0} down</text>
</g>
<g fill="{green}" transform="translate({ax} {ay})">
<path d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="2"/>
<text x="24" y="4" text-anchor="start">Accepted ({x:.0}, {y:.0})</text>
</g>
<g text-anchor="start">
<text x="648" y="203" font-size="25" fill="{blue}">1. Minimize violation</text>
<text x="648" y="244">At the start, <tspan font-style="italic">x</tspan> exceeds its limit by {left:.0}.</text>
<text x="648" y="273">Moving left by at least {left:.0} reaches the striped</text>
<text x="648" y="302">region. Every point there satisfies the limit.</text>
<text x="648" y="388" font-size="25" fill="{purple}">2. Minimize cost at zero violation</text>
<text x="648" y="429">Going farther left leaves less room to descend.</text>
<text x="648" y="458">At <tspan font-style="italic">x</tspan> = {x:.0}, the drop is {down:.0} since {left:.0}<tspan dy="-7" font-size="15">2</tspan><tspan dy="7"> + {down:.0}</tspan><tspan dy="-7" font-size="15">2</tspan><tspan dy="7"> = {radius:.0}</tspan><tspan dy="-7" font-size="15">2</tspan><tspan dy="7">.</tspan></text>
<text x="648" y="523">The arrows describe one trial. COBYLA evaluates</text>
<text x="648" y="552">only the endpoint, where <tspan font-style="italic">y</tspan> = {cost:.0}.</text>
</g></g></svg>"##,
        ax + 21.0,
        (cx + ax) / 2.0,
        cy - 13.0,
        ay - 29.0,
    ).unwrap();
    SvgPlot {
        svg,
        plotted: 2,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
