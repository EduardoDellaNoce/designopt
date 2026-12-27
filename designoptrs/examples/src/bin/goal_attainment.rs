//! See how goal attainment moves the minimax solution.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin goal_attainment`.
//! A plain run saves `Console Output.txt` and `goal_attainment.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files.
//!
//! Minimax lowers an upper bound t on the two objectives x and 1 − x.
//! Their sum is one, so the larger value is at least 0.50. The objectives
//! attain this lower bound when they tie.
//!
//! Now set upper goals of 0.60 and 0.90. With unit weights, goal attainment
//! lowers an upper bound gamma on the two deviations from these goals.
//! Their sum is −0.50, so the larger deviation is at least −0.25.
//! The deviations tie at x = 0.35. Both objectives lie 0.25 below their goals.
//!
//! The shaded regions show all feasible bounds within the plotted ranges.
//! Sequential quadratic programming finds the marked designs. The constant
//! sums explain why these particular solutions minimize their bounds.
//! See [`designopt_point::goal_attainment`] for other weights.

//!
//! The dashboard shows the goal attainment solve. Compare its upper bound with both raw costs.
//! Try equal goals. Does the minimax design move?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::FONT_FAMILY;
use designopt_point::scalarized_pareto_front::VectorProblem;
use designopt_point::workflow::{
    PointSolver, SolveResult, SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{PointBounds, goal_attainment_problem, goal_outcomes, minimax_problem};
use ndarray::{ArrayView1, array};

const GOALS: [f64; 2] = [0.60, 0.90];

/// Solve both problems and check that each bound touches both lines.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare minimax and goal attainment on two opposing objectives.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objectives = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0]]);
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.2].view());
    let solver = PointSolver::Sqp(Default::default());
    let minimize = |scalar: &mut designopt_point::workflow::PointProblem<'_, '_>| {
        solve(
            scalar,
            SolverSelection::Native(&solver),
            &WorkflowOptions::default(),
        )
    };
    let tie = (1. - GOALS.iter().sum::<f64>()) / 2.;
    say!(
        out,
        "The larger deviation is at least {tie:.2}. At equality x = {:.2}.",
        tie + GOALS[0]
    );
    let minimax = minimax_problem().with_problem(&mut problem, minimize)?;
    let transformation = goal_attainment_problem(ArrayView1::from(&GOALS), array![1., 1.].view())?;
    let goals = transformation.with_problem(&mut problem, minimize)?;

    if goal_outcomes(&transformation, &mut problem, &goals)? != [Some(true), Some(true)] {
        return Err(DesignOptError::Numerical(
            "Both objectives must meet their goals.".into(),
        ));
    }
    explain_steps(&out, &minimax, &goals)?;

    let scalar = &goals;
    let designopt_point::workflow::SolverDetails::Constrained(local) = &scalar.details else {
        return Err(DesignOptError::Numerical(
            "Expected a constrained local search.".into(),
        ));
    };
    let path = designopt_examples::gradient_views::recorded_path(
        scalar.initial_point.view(),
        scalar.initial_objective_value,
        local
            .history
            .iter()
            .map(|r| (r.iteration, r.point.view(), r.objective_value)),
    );

    let limits = PointBounds::new(array![0., f64::NEG_INFINITY], array![1., f64::INFINITY])?;
    use designopt_point::constrained::{ConstraintResiduals, ConstraintTolerances};
    designopt_examples::gradient_views::show_constrained(
        &out,
        "Goal attainment",
        local,
        scalar.initial_point.view(),
        &limits,
        |x| x[1],
        |x| {
            ConstraintResiduals::new(
                array![x[0] - GOALS[0] - x[1], 1. - x[0] - GOALS[1] - x[1]],
                array![],
            )
        },
        &ConstraintTolerances::uniform(2, 0, 1e-6)?,
    )?;

    if out.folder().is_some() {
        let raw = ndarray::Array2::from_shape_fn((path.points.nrows(), 2), |(i, j)| {
            if j == 0 {
                path.points[[i, 0]]
            } else {
                1. - path.points[[i, 0]]
            }
        });
        let scalar: Vec<_> = path
            .objective_values
            .iter()
            .map(|x| x.unwrap_or(f64::NAN))
            .collect();
        let view = designopt_plotting::scalarized_objectives_svg(
            &designopt_plotting::ScalarizedObjectiveData {
                iterations: &path.iterations,
                base_objectives: raw.view(),
                scalar_objectives: &scalar,
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: 640,
                height: 440,
                ..Default::default()
            },
        )?;
        out.write_svg("objectives.svg", &view)?;
    }

    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    minimax: &SolveResult,
    goals: &SolveResult,
) -> Result<()> {
    for (result, targets) in [(minimax, [0.0, 0.0]), (goals, GOALS)] {
        let (x, bound) = (result.point[0], result.point[1]);
        let touches = |value: f64| (value - bound).abs() <= 1e-7;
        if !(result.success
            && result.feasible == Some(true)
            && result.objective_value.is_some_and(touches)
            && touches(x - targets[0])
            && touches(1.0 - x - targets[1])
            && result.final_constraints.as_ref().is_some_and(|row| {
                row.inequality.len() == 2 && row.inequality.iter().all(|r| r.abs() <= 1e-7)
            }))
        {
            return Err(DesignOptError::Numerical(
                "Both inequalities must be active at each solution.".into(),
            ));
        }
    }
    say!(
        out,
        "Minimax gives x = {:.2} and t = {:.2}.",
        minimax.point[0],
        minimax.point[1]
    );
    say!(
        out,
        "Goal attainment gives x = {:.2} and gamma = {:.2}.",
        goals.point[0],
        goals.point[1]
    );
    say!(
        out,
        "Both objectives lie {:.2} below their goals.",
        -goals.point[1]
    );
    if out.folder().is_some() {
        out.write_svg("goal_attainment.svg", &comparison(minimax, goals))?;
    }
    Ok(())
}

/// Draw the two upper envelopes at the same scale, centered on the measured ties.
fn comparison(minimax: &SolveResult, goals: &SolveResult) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465971";
    let blue = "#006795";
    let rust = "#a63e14";
    let title = "How goals move the minimax solution";
    let first = r#"f<tspan dy="4" font-size="13">1</tspan><tspan dy="-4">"#;
    let second = r#"f<tspan dy="4" font-size="13">2</tspan><tspan dy="-4">"#;
    let minus = r#"<tspan stroke="currentColor" stroke-width="0.6">−</tspan>"#;
    let (g1, g2) = (GOALS[0], GOALS[1]);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="700" viewBox="0 0 1080 700">
<title>{title}</title>
<desc>Each dot marks the lowest point of a shaded feasible region. Subtracting the goals moves the tie to a smaller design. The arrow shows the margin below both goals.</desc>
<rect width="1080" height="700" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18" color="{ink}">
<text x="540" y="38" font-size="28">{title}</text>
<text x="540" y="73" fill="{gray}">An upper bound must lie on or above both lines. Each dot marks the lowest feasible bound.</text>
<g font-size="22">
<text x="299" y="119">Minimax</text>
<text x="841" y="119">Goal attainment with unit weights</text>
</g>
<g fill="{gray}">
<text x="299" y="148">The objectives tie at the minimum</text>
<text x="841" y="148">Goals of {g1:.2} for {first} and {g2:.2} for </tspan>{second} </tspan></text>
</g>"##
    );
    for (offset, result, targets, axis, symbol) in [
        (95, minimax, [0., 0.], "Bound on objectives", "t"),
        (637, goals, GOALS, "Bound on deviations", "γ"),
    ] {
        let design = result.point[0];
        let bound = result.point[1];
        let cx = 408.0 * design;
        let y = |value: f64| 351.0 - 280.0 * (value - bound);
        write!(
            svg,
            r##"<g transform="translate({offset} 0)">
<text transform="translate(-71 351) rotate(-90)">{axis}  {symbol}</text>
<text x="204" y="589">Design x</text>
<path d="M0 533H408" stroke="#b5c3d0" stroke-width="1.3"/>
<g fill="{gray}" font-size="16">"##
        )
        .unwrap();
        for i in 0..=4 {
            let x = f64::from(i) / 4.0;
            let value = (bound * 4.0).round() / 4.0 + x - 0.5;
            let label = format!("{value:.2}").replace('-', minus);
            write!(
                svg,
                r##"<path d="M0 {:.2}H408" stroke="#dce3eb"/>
<text x="-11" y="{:.2}" text-anchor="end">{label}</text>
<text x="{}" y="558">{x:.2}</text>"##,
                y(value),
                y(value) + 5.0,
                408.0 * x
            )
            .unwrap();
        }
        let (rise_start, rise_end) = (y(-targets[0]), y(1.0 - targets[0]));
        let (fall_start, fall_end) = (y(1.0 - targets[1]), y(-targets[1]));
        let dash_offset = if offset == 95 { 0 } else { 18 };
        let label = format!("{bound:.2}").replace('-', minus);
        write!(svg, r##"</g>
<path d="M0 169H408V{rise_end}L{cx} 351L0 {fall_start}Z" fill="#dceff6"/>
<path d="M0 {rise_start}L408 {rise_end}" stroke="{blue}" stroke-width="3.8"/>
<path d="M0 {fall_start}L408 {fall_end}" stroke="{rust}" stroke-width="3.8" stroke-dasharray="14 6.25" stroke-dashoffset="{dash_offset}"/>
<text x="{cx}" y="229">Feasible bounds</text>
<circle cx="{cx}" cy="351" r="9.5" stroke="white" stroke-width="2"/>
<rect x="{}" y="397" width="102" height="53" fill="white"/>
<g font-size="19">
<text x="{cx}" y="414">x = {design:.2}</text>
<text x="{cx}" y="441">{symbol} = {label}</text>
</g>"##, cx - 51.0).unwrap();
        if offset == 95 {
            write!(
                svg,
                r#"<text x="60" y="405" fill="{blue}">{first} = x</tspan></text>
<text x="328" y="391" fill="{rust}" color="{rust}">{second} = 1 {minus} x</tspan></text>"#
            )
            .unwrap();
        } else {
            write!(svg, r#"<text x="49" y="382" fill="{blue}" color="{blue}">{first} {minus} {g1:.2}</tspan></text>
<text x="306" y="405" fill="{rust}" color="{rust}">{second} {minus} {g2:.2}</tspan></text>
<path d="M0 {:.2}H408" stroke="{gray}" stroke-width="2" stroke-dasharray="2 5"/>
<text x="341" y="304" fill="{gray}" font-size="17">Goal threshold</text>
<path d="M{cx} {:.2}V331" stroke="{ink}" stroke-width="2"/>
<path transform="translate({cx} 338)" d="M0 0L-5 -11H5Z"/>
<text x="{}" y="310" text-anchor="start">{:.2}</text>"#, y(0.0), y(0.0), cx + 10.0, -bound).unwrap();
        }
        svg.push_str("</g>");
    }
    write!(svg, r#"<text x="540" y="641">Shaded points on or below the dotted line meet both goals.</text>
<text x="540" y="677" font-size="20">At x = {:.2}, {first} = {:.2} and </tspan>{second} = {:.2}.</tspan> Each lies {:.2} below its goal.</text>
</g></svg>"#, goals.point[0], goals.point[0], 1.0 - goals.point[0], -goals.point[1]).unwrap();
    SvgPlot {
        svg,
        plotted: 2,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
