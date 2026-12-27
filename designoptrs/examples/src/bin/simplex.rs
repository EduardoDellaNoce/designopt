//! See how the dual simplex reassigns three hours after a bound changes.
//!
//! A workshop can spend six hours on two jobs. Each hour on job x saves two
//! cost units. Each hour on job y saves one. Minimize the remaining cost
//! `12 - 2x - y` with nonnegative hours and `x + y <= 6`.
//!
//! The old optimum gives all six hours to x. The simplex basis identifies
//! which variable the constraint row determines. Here the row gives
//! `x = 6 - y - s`, where the slack s counts idle hours. Both y and s are zero.
//! Substitution gives cost `y + 2s`. The coefficients 1 and 2 are the reduced
//! costs. Both are nonnegative, so the basis is dual feasible.
//!
//! Limiting x to three hours makes the old plan infeasible. The reduced costs
//! stay the same. Increasing either y or s by one reduces x by one.
//! The dual ratio test chooses y because it costs less per hour of repair.
//! One pivot fixes x at its new upper bound and lets the row determine y.
//! The plan attains the lower bound `12 - (x + y) - x >= 12 - 6 - 3 = 3`.
//!
//! A fresh solve starts at the origin. A pivot exchanges a basic variable
//! with another variable and can move to an adjacent vertex. The first
//! pivot assigns three hours to x. The second spends the rest on y.
//!
//! Pivot counts on the revised problem exclude the original solve and the
//! work to reconstruct the basis. A warm start can take more pivots on other
//! problems. See [bounded dual simplex](designopt_point::programming#bounded-dual-simplex).
//!
//! Compare the paths in `decision.svg`. Why can the first cold pivot leave three hours idle?
//! Run `cargo run -p designopt-examples --bin simplex` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_constraint_replay};
use designopt_examples::progress_views::ConstraintReplay;
use designopt_examples::{RunOptions, say};
use designopt_plotting::style::{BLUE, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_plotting::{ConstraintRecord, SvgPlot};
use designopt_point::OptimizationStatus;
use designopt_point::PointBounds;
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::programming::{
    LinearProgram, ProgramBounds, ProgramResult, SimplexOptions, solve_linear_program,
};
use ndarray::ArrayView1;
use ndarray::{Array1, array};

fn hours(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p[0] + p[1] - 6.], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare simplex starts after a bound changes.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = ProgramBounds::new(array![0., 0.], array![f64::INFINITY, f64::INFINITY])?;
    let mut program = LinearProgram::new(array![-2., -1.], bounds)?;
    program.constant = 12.;
    program.constraints.inequality_matrix = array![[1., 1.]];
    program.constraints.inequality_rhs = array![6.];
    let old = solve_linear_program(&program, &SimplexOptions::default())?;
    if old.status != OptimizationStatus::Optimal
        || old.point != array![6., 0.]
        || old.objective_value != Some(0.)
        || old.basis.as_ref().is_none_or(|basis| basis.columns != [0])
        || old.tableau != Some(array![[1., 1., 1., 6.]])
    {
        return Err(DesignOptError::Numerical(
            "The original basis must give x = 6 - y - s.".into(),
        ));
    }

    program.bounds.upper[0] = 3.;
    let warm = solve_linear_program(
        &program,
        &SimplexOptions {
            warm_start: old.basis.clone(),
            ..Default::default()
        },
    )?;
    let cold = solve_linear_program(&program, &SimplexOptions::default())?;

    // Since x + y <= 6 and x <= 3, no plan costs less than 12 - 6 - 3.
    explain_steps(&out, &program, &old, &warm, &cold)?;

    let cost = |p: ArrayView1<'_, f64>| 12. - 2. * p[0] - p[1];
    let path = recorded_path(
        cold.initial_point.view(),
        Some(cost(cold.initial_point.view())),
        cold.history
            .iter()
            .map(|step| (step.iteration, step.point.view(), cost(step.point.view()))),
    );
    // x >= 0 and x + y <= 6 imply y <= 6. Show the entire feasible polygon.
    let bounds = PointBounds::new(
        program.bounds.lower.clone(),
        array![program.bounds.upper[0], 6.],
    )?;
    let mut records = Vec::new();
    for (path_row, p) in path.points.rows().into_iter().enumerate() {
        let violation = hours(p)?.violation();
        records.push(ConstraintRecord {
            path_row,
            violation,
            feasible: violation == 0.,
        });
    }
    let replay = ConstraintReplay {
        iterations: path.iterations.iter().map(|&k| k as usize).collect(),
        objective: path.points.rows().into_iter().map(cost).collect(),
        path: path.points,
        records,
        tolerance: Some(0.),
    };
    show_constraint_replay(&out, "Simplex", &replay, &bounds, cost, hours)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    program: &LinearProgram,
    old: &ProgramResult,
    warm: &ProgramResult,
    cold: &ProgramResult,
) -> Result<()> {
    let bound = 12. - 6. - program.bounds.upper[0];
    let first_x = program.bounds.upper[0].min(6.);
    let idle = array![first_x, 0.];
    say!(
        out,
        "A fresh solve can spend {first_x} hours on x before the new bound blocks it."
    );
    let idle_cost = 12. - 2. * idle[0];
    for result in [warm, cold] {
        if result.status != OptimizationStatus::Optimal
            || result.feasible != Some(true)
            || result.point != array![3., 3.]
            || result.objective_value != Some(bound)
            || !result
                .evidence
                .dual_lower_bound
                .is_some_and(|v| (v - bound).abs() < 1e-10)
        {
            return Err(DesignOptError::Numerical(
                "Both plans must attain the independent cost bound.".into(),
            ));
        }
    }
    // A cold fallback has no upper-bound choices in its pivot records.
    if warm.n_iterations != 1
        || warm.history.len() != 1
        || warm.history[0].basis != [1]
        || warm.history[0].at_upper.as_deref() != Some(&[true, false][..])
        || warm.history[0].point != warm.point
        || warm.history[0].objective_value != Some(bound)
        || cold.n_iterations != 2
        || cold.history.len() != 2
        || cold.initial_point != array![0., 0.]
        || cold.history[0].point != idle
        || cold.history[0].objective_value != Some(idle_cost)
        || cold.history[1].point != cold.point
        || cold.history[1].objective_value != Some(bound)
    {
        return Err(DesignOptError::Numerical(
            "The recorded pivots must follow the illustrated paths.".into(),
        ));
    }

    say!(
        out,
        "The old plan {} exceeds the new limit on x by 3 hours.",
        old.point
    );
    say!(
        out,
        "Leaving 3 hours idle costs {idle_cost}. Moving them to y costs {bound}."
    );
    for (name, result) in [("Warm", warm), ("Cold", cold)] {
        let count = result.n_iterations;
        let unit = if count == 1 { "pivot" } else { "pivots" };
        say!(
            out,
            "{name} start used {count} {unit} on the revised problem."
        );
        for step in &result.history {
            say!(
                out,
                "  Pivot {} reached {} at cost {}.",
                step.iteration,
                step.point,
                step.objective_value.expect("checked pivot cost")
            );
        }
        say!(
            out,
            "The verified lower bound is {:.0}.",
            result
                .evidence
                .dual_lower_bound
                .expect("checked lower bound")
        );
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &paths_svg(old, warm, cold, idle_cost))?;
    }

    say!(
        out,
        "{} after {} iterations. Final design {}.",
        cold.status.as_str(),
        cold.n_iterations,
        cold.point
    );
    Ok(())
}

/// Show the retained pivots with the same coordinate scales in both panels.
fn paths_svg(
    old: &ProgramResult,
    warm: &ProgramResult,
    cold: &ProgramResult,
    idle_cost: f64,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let purple = "#833978";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(BLUE, 0.75));
    let green = hex(darker_color(GOOD_COLOR, 0.75));
    let title = "Why does the warm start take fewer pivots than the cold start here?";
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let y = r#"<tspan font-style="italic">y</tspan>"#;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="780" viewBox="0 0 1320 780">
<title>{title}</title>
<desc>The new limit excludes the old optimum (6, 0). One dual pivot moves to (3, 3). Two primal pivots move from (0, 0) through (3, 0) to the same optimum.</desc>
<rect width="1320" height="780" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="19">
<text x="660" y="48" font-size="32">{title}</text>
<text x="660" y="98" font-size="22" fill="{gray}">Minimize cost 12 − 2{x} − {y} with up to 6 hours split between jobs. Job {x} can now use at most 3 hours.</text>
<g font-size="24">
<text x="362" y="161">Warm start from the old basis ({} dual pivot)</text>
<text x="1008" y="161">Cold start from zero ({} primal pivots)</text>
</g>"##,
        warm.n_iterations, cold.n_iterations
    );

    let project = |point: &Array1<f64>| (114. + 77. * point[0], 536. - 54. * point[1]);
    // The warm result clips initial_point to the box. Show the old basic solution
    // to make the three-hour violation visible.
    for (offset, start, result) in [(0, &old.point, warm), (646, &cold.initial_point, cold)] {
        let warm_panel = offset == 0;
        // The second cold pivot follows the limit from (3, 0) to (3, 3).
        write!(
            svg,
            r##"<g transform="translate({offset} 0)">
<path d="M114 212V536H345V374Z" fill="#e1f1eb"/>
<path d="M345 374V536H576Z" fill="#f4e8f1"/>
<path d="M114 212V536H576Z" fill="none" stroke="{gray}" stroke-width="2" stroke-linejoin="round"/>
<path d="M345 201V359M345 390V526" stroke="{purple}" stroke-dasharray="10 5" stroke-width="2.8"/>
<text x="360" y="225" text-anchor="start" fill="{purple}">New limit  {x} = 3</text>
<text transform="translate(224 258) rotate(35)" fill="{gray}">{x} + {y} = 6</text>
<text x="208" y="382" fill="{green}">Feasible</text>
<text x="418" y="498" fill="{purple}">Excluded</text>
<text transform="translate(69 374) rotate(-90)" font-size="21">Hours on job {y}</text>
<text x="362" y="590" font-size="21">Hours on job {x}</text>
<g fill="{gray}">"##
        )
        .unwrap();
        for hour in 0..=6 {
            write!(
                svg,
                r#"<text x="{}" y="565">{hour}</text>
<text x="89" y="{}">{hour}</text>"#,
                114 + 77 * hour,
                542 - 54 * hour
            )
            .unwrap();
        }
        svg.push_str("</g>");
        let (sx, sy) = project(start);
        let mut origin = (sx, sy);
        for step in &result.history {
            let (ax, ay) = origin;
            let (bx, by) = project(&step.point);
            let dx = bx - ax;
            let dy = by - ay;
            let angle = dy.atan2(dx).to_degrees();
            let base = dx.hypot(dy) - 30.;
            write!(
                svg,
                r#"<g transform="translate({ax} {ay}) rotate({angle})">
<path d="M8 0H{base}" stroke="{blue}" stroke-width="4.3"/>
<path d="M{base} -8l16 8 -16 8Z" fill="{blue}"/></g>"#
            )
            .unwrap();
            write!(
                svg,
                r#"<g transform="translate({} {})">
<circle r="11" fill="{blue}"/>
<text y="5" fill="white" font-size="16">{}</text></g>"#,
                (ax + bx) / 2.,
                (ay + by) / 2.,
                step.iteration
            )
            .unwrap();
            origin = (bx, by);
        }
        let (fx, fy) = project(&result.point);
        write!(
            svg,
            r#"<circle cx="{sx}" cy="{sy}" r="8.5" stroke="white" stroke-width="2"/>
<g fill="{green}">
<path transform="translate({fx} {fy})" d="M0 -13L13 0L0 13L-13 0Z" stroke="white" stroke-width="2"/>
<text x="363" y="347" text-anchor="start">Best plan (3, 3)</text>
<text x="363" y="371" text-anchor="start">Cost {}</text>
</g>"#,
            result.objective_value.expect("checked final cost")
        )
        .unwrap();
        if warm_panel {
            write!(
                svg,
                r#"<text x="576" y="383">Old plan (6, 0)</text>
<text x="576" y="407">Cost 0</text>
<text x="576" y="431">{x} exceeds 3 h</text>
<path d="M576 440V525" stroke="{ink}" stroke-width="1.5"/>
<g fill="{gray}">
<circle cx="345" cy="536" r="7" stroke="{gray}" stroke-width="2.6" fill="white"/>
<text x="219" y="462">Costlier alternative</text>
<text x="219" y="486">3 h idle, cost {idle_cost}</text>
<path d="M263 493L336 531" stroke="{gray}" stroke-width="1.5"/>
</g>
<g font-size="21">
<text x="362" y="640">Each hour taken from {x} costs 1 extra on {y} or 2 if idle.</text>
<text x="362" y="667">These positive reduced costs keep the basis dual feasible.</text>
<text x="362" y="694">One dual pivot shifts the 3 excess hours from {x} to {y}.</text>
</g>"#
            )
            .unwrap();
        } else {
            let first = &cold.history[0];
            let (px, py) = project(&first.point);
            write!(
                svg,
                r#"<text x="126" y="493" text-anchor="start">Start (0, 0)</text>
<text x="126" y="517" text-anchor="start">Cost 12</text>
<g fill="{blue}">
<circle cx="{px}" cy="{py}" r="8" stroke="white" stroke-width="2"/>
<text x="228" y="426">Pivot 1 (3, 0)</text>
<text x="228" y="450">Cost {}</text>
<path d="M259 457L336 529" stroke="{blue}" stroke-width="1.5"/>
</g>
<g font-size="21">
<text x="362" y="640">The feasible start leaves all 6 hours idle.</text>
<text x="362" y="667">Job {x} saves twice as much per hour, so it goes first.</text>
<text x="362" y="694">Pivot 2 follows the limit {x} = 3 to add hours on {y}.</text>
</g>"#,
                first.objective_value.expect("checked pivot cost")
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(
        svg,
        r#"<text x="660" y="749" font-size="21" fill="{gray}">Cost 12 − ({x} + {y}) − {x} cannot fall below 12 − 6 − 3 = 3. Pivot counts exclude the original solve.</text>
</g></svg>"#
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: 2 + warm.history.len() + cold.history.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
