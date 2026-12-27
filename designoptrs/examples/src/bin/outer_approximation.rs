//! See how a tangent cut changes the next integer choice in outer approximation.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin outer_approximation`.
//! Add `-- --no-show` to save the figures without opening them.
//! Add `-- --diagnostics` to start another search at the optimal pair (1, 3).
//! Does the first tangent already certify its cost? Compare with `decision.svg`.
//!
//! Minimize the continuous cost y with `y >= f(k) = 2k² - 3k + 4`.
//! Fixing k at 0, 1, 2 or 3 gives a least feasible y of 4, 3, 6 or 13.
//! A tangent cut requires y to lie on or above the tangent at a tested integer a.
//! The curve exceeds that line by `2(k - a)²`, so every feasible pair passes the cut.
//! The linear master replaces the curve with all the cuts so far.
//! It chooses the integer where the highest tangent gives the smallest y.
//!
//! The tangent `4 - 3k` at 0 sends the master to 3, where the least feasible y is 13.
//! The new tangent `9k - 14` meets the first at 1.5. The master cannot choose
//! that crossing. It picks 1 and gives a lower bound of 1. The continuous solve
//! gives y = 3 there. The tangent `k + 2` raises the bound to the feasible cost.
//! The certificate relies on convexity and exact derivatives.
//! See [`designopt_point::outer_approximation`] for the method.
//!
//! To inspect the second decision, stop at `check_masters` in a debugger.
//! Compare `result.history[1].master.point` with `result.local_runs[1].start`.
//! The master adds a third coordinate for the cost.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_examples::{
    gradient_views::show_constraint_replay, progress_views::ConstraintReplay,
};
use designopt_plotting::ConstraintRecord;
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BLUE, FONT_FAMILY};
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    NonlinearConstraints,
};
use designopt_point::outer_approximation::{
    OuterApproximationOptions, OuterApproximationResult, outer_approximation_with_callbacks,
};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};

const INTEGERS: [f64; 4] = [0., 1., 2., 3.];

fn cost(k: f64) -> f64 {
    2. * k.powi(2) - 3. * k + 4.
}

fn slope(k: f64) -> f64 {
    4. * k - 3.
}

fn residuals(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![cost(x[0]) - x[1]], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Follow the integer choices in outer approximation.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[1]);
    let mut rows = residuals;
    let mut constraints =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let bounds = PointBounds::new(array![0., -8.], array![3., 24.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 4.].view());
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut constraints);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0., 1.]);
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[slope(x[0]), -1.]],
            equality: Array2::zeros((0, 2)),
        })
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        jacobian: Some(&mut jacobian),
        ..Default::default()
    };
    let options = OuterApproximationOptions {
        assume_convex: true,
        ..Default::default()
    };
    let result = outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    let anchors = check_masters(&result)?;
    say!(
        out,
        "Fixed integer costs {:?}. The tangent at zero gives {:?}.",
        INTEGERS.map(cost),
        INTEGERS.map(|k| 4. - 3. * k)
    );
    explain_steps(&out, &result, &anchors)?;

    if out.diagnostics() {
        problem.initial_design = array![[1., 3.]];
        let trial =
            outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
        let first = trial
            .history
            .first()
            .ok_or_else(|| DesignOptError::Numerical("Missing first master.".into()))?;
        say!(
            out,
            "Starting at (1, 3) gives first master {}. Bound {:?}   feasible cost {}. Final status {}.",
            first.master.point,
            first.lower_bound,
            first.objective_value,
            trial.status.as_str()
        );
        if first.lower_bound != Some(2.)
            || first.objective_value != 3.
            || trial.status != OptimizationStatus::Optimal
            || trial.lower_bound != Some(3.)
        {
            return Err(DesignOptError::Numerical(
                "The first tangent at k = 1 must underestimate the cost at k = 0.".into(),
            ));
        }
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &decision_svg(&result, &anchors))?;
        let path = result.trajectory();
        let initial = residuals(result.initial_point.view())?;
        let records = std::iter::once(&initial)
            .chain(result.history.iter().map(|s| &s.constraints))
            .enumerate()
            .map(|(path_row, row)| ConstraintRecord {
                path_row,
                violation: row.violation(),
                feasible: row.violation() == 0.,
            })
            .collect();
        let replay = ConstraintReplay {
            path: path.points,
            iterations: path.iterations.iter().map(|&k| k as usize).collect(),
            objective: path
                .objective_values
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
            records,
            tolerance: Some(0.),
        };
        show_constraint_replay(
            &out,
            "Outer approximation",
            &replay,
            &problem.bounds,
            |p| p[1],
            residuals,
        )?;
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &OuterApproximationResult,
    anchors: &[f64],
) -> Result<()> {
    for (step, &a) in result.history.iter().zip(anchors) {
        say!(
            out,
            "Master {} adds y >= {} k {:+} and chooses k = {}, y = {}. The curve requires y >= {}. Best feasible cost {}.",
            step.iteration,
            slope(a),
            cost(a) - slope(a) * a,
            step.master.point[0],
            step.master.point[1],
            cost(step.master.point[0]),
            step.objective_value
        );
    }
    say!(
        out,
        "{} at {} after {} master solves and {} continuous solves. Lower bound {}. Absolute gap {}.",
        result.status.as_str(),
        result.point,
        result.n_iterations,
        result.local_runs.len(),
        result.lower_bound.expect("checked bound"),
        result.absolute_gap.expect("checked gap")
    );
    Ok(())
}

/// Reconstruct the highest tangent from the integers already fixed by the solver.
fn minimum_y(k: f64, anchors: &[f64]) -> f64 {
    anchors
        .iter()
        .map(|&a| cost(a) + slope(a) * (k - a))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Enumerate each linear master and the original problem independently.
fn check_masters(result: &OuterApproximationResult) -> Result<Vec<f64>> {
    let anchors: Vec<_> = result
        .local_runs
        .iter()
        .enumerate()
        .filter(|(i, _)| !result.feasibility_runs.contains(i))
        .map(|(_, run)| run.start[0])
        .collect();
    let best = INTEGERS.map(cost).into_iter().fold(f64::INFINITY, f64::min);
    if result.status != OptimizationStatus::Optimal
        || result.history.len() != 3
        || anchors.len() != result.history.len()
        || result.objective_value != Some(best)
        || result.lower_bound != Some(best)
        || result.absolute_gap != Some(0.)
        || result.feasible != Some(true)
        || result.point != array![1., best]
        || cost(result.point[0]) != best
    {
        return Err(DesignOptError::Numerical(
            "The final bounds must agree with the four fixed costs.".into(),
        ));
    }
    let mut next = result.initial_point[0];
    for (i, step) in result.history.iter().enumerate() {
        let master = &step.master;
        let allowed = INTEGERS.map(|k| minimum_y(k, &anchors[..=i]));
        let lowest = allowed.into_iter().fold(f64::INFINITY, f64::min);
        let k = master.point[0];
        if anchors[i] != next
            || master.status != OptimizationStatus::Optimal
            || !INTEGERS.contains(&k)
            || minimum_y(k, &anchors[..=i]) != lowest
            || master.point[1] != lowest
            || master.lower_bound != Some(lowest)
            || step.lower_bound != Some(lowest)
        {
            return Err(DesignOptError::Numerical(
                "The reconstructed tangents must reproduce each master decision.".into(),
            ));
        }
        next = k;
    }
    Ok(anchors)
}

/// Show the active part of each tangent and the chosen integer at each solve.
fn decision_svg(result: &OuterApproximationResult, anchors: &[f64]) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let purple = "#833978";
    let [r, g, b] = BLUE;
    let blue = format!("#{r:02x}{g:02x}{b:02x}");
    let k = r#"<tspan font-style="italic">k</tspan>"#;
    let y = r#"<tspan font-style="italic">y</tspan>"#;
    let title = "How tangent cuts change the integer choice";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="770" viewBox="0 0 1420 770">
<title>{title}</title>
<desc>Tangents at 0, 3 and 1 raise the master bound from −5 to 1 to 3. At integer 1 the bound meets the least feasible cost.</desc>
<rect width="1420" height="770" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="710" y="49" font-size="33">{title}</text>
<text x="710" y="101" font-size="23" fill="{gray}">Minimize {y} on or above {y} = 2{k}<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> − 3</tspan>{k} + 4 for {k} = 0, 1, 2, 3.<tspan dx="22">The master uses the highest tangent at each </tspan>{k}.</text>
<g text-anchor="start" transform="translate(0 150)">
<path d="M57 0h34" stroke="{gray}" stroke-width="2.3" stroke-dasharray="7 4"/>
<text x="100" y="7">Original curve</text>
<path d="M255 0h34" stroke="{blue}" stroke-width="4.5" stroke-dasharray="5 6"/>
<text x="298" y="7">Earlier cuts</text>
<path d="M430 0h34" stroke="{purple}" stroke-width="4.5"/>
<text x="473" y="7">New cut</text>
<rect x="576" y="-9" width="34" height="18" fill="#eaf1fa" stroke="#c4d2e3"/>
<text x="619" y="7">Gap below the curve</text>
<circle cx="838" r="6"/>
<text x="854" y="7">Lowest master {y} at each integer</text>
<path d="M1173 -13l13 13 -13 13 -13 -13Z"/>
<text x="1194" y="7">Master choice ({k}, {y})</text>
</g>
<text transform="translate(35 419) rotate(-90)" font-size="22">Cost {y}</text>"##
    );
    let px = |x: f64| 118. * (x - 1.5);
    let py = |value: f64| 278. + 15.5 * (13. - value);
    let captions = [
        [
            format!("The master picks {k} = 3 for the next cut."),
            format!("The cut at {k} = 0 is loose at {k} = 3."),
        ],
        [
            format!("The cuts cross at the noninteger {k} = 1.5."),
            format!("The master picks {k} = 1 for the next cut."),
        ],
        [
            "The bound meets the feasible cost.".into(),
            format!("The minimum is {y} = 3 at {k} = 1."),
        ],
    ];
    for (i, step) in result.history.iter().enumerate() {
        let center = 290 + 447 * i;
        let a = anchors[i];
        let active = &anchors[..=i];
        write!(
            svg,
            r#"<g transform="translate({center} 0)">
<text y="232" font-size="23">Master {} with a new cut at {k} = {a}</text>"#,
            step.iteration
        )
        .unwrap();
        for value in [-5., 0., 4., 9., 13.] {
            let top = py(value);
            write!(
                svg,
                r##"<path d="M-197 {top}h394" stroke="#dce3eb" stroke-width="1"/>"##
            )
            .unwrap();
            if i == 0 {
                write!(
                    svg,
                    r#"<text x="-210" y="{}" fill="{gray}" text-anchor="end">{}</text>"#,
                    top + 7.,
                    value.to_string().replace('-', "−")
                )
                .unwrap();
            }
        }
        // Tangents to this quadratic meet halfway between their anchors.
        // Half-integer samples therefore include every corner of the master.
        let mut envelope = String::new();
        let mut latest = String::new();
        for j in 0..=6 {
            let x = f64::from(j) / 2.;
            let height = minimum_y(x, active);
            let vertex = format!("{} {} ", px(x), py(height));
            envelope.push_str(&vertex);
            if height == cost(a) + slope(a) * (x - a) {
                latest.push_str(&vertex);
            }
        }
        // The intersection of the endpoint tangents controls the quadratic Bézier arc.
        let control = py(cost(0.) + 1.5 * slope(0.));
        let curve = format!("Q0 {control} -177 {}", py(cost(0.)));
        write!(
            svg,
            r##"<path d="M{envelope}L177 {}{curve}Z" fill="#eaf1fa"/>
<path d="M177 {}{curve}" fill="none" stroke="{gray}" stroke-width="2.3" stroke-dasharray="7 4"/>
<path d="M{envelope}" fill="none" stroke="{blue}" stroke-width="4.5" stroke-dasharray="5 6"/>
<path d="M{latest}" fill="none" stroke="{purple}" stroke-width="4.5"/>"##,
            py(cost(3.)),
            py(cost(3.))
        )
        .unwrap();
        for x in INTEGERS {
            let cx = px(x);
            let cy = py(minimum_y(x, active));
            write!(
                svg,
                r#"<circle cx="{cx}" cy="{cy}" r="6" stroke="white" stroke-width="1.8"/>
<text x="{cx}" y="601" fill="{gray}">{x}</text>"#
            )
            .unwrap();
        }
        let x = step.master.point[0];
        let bound = step.master.point[1];
        let cx = px(x);
        let cy = py(bound);
        let required = cost(x);
        if bound < required {
            let top = py(required);
            let (tx, ty, align) = if i == 0 {
                svg.push_str(r#"<rect x="-122" y="265" width="286" height="26" fill="white"/>"#);
                (cx - 20., top + 6., "end")
            } else {
                write!(
                    svg,
                    r#"<path d="M{cx} {}v43" stroke="{gray}" stroke-width="1.6"/>"#,
                    top - 52.
                )
                .unwrap();
                (cx - 10., top - 61., "middle")
            };
            write!(svg,r#"<circle cx="{cx}" cy="{top}" r="7" stroke="{gray}" stroke-width="2.8" fill="white"/>
<text x="{tx}" y="{ty}" text-anchor="{align}" fill="{gray}">At {k} = {x}, least feasible {y} = {required}</text>"#).unwrap();
        }
        let (tx, ty) = if i == 0 {
            (cx - 90., cy + 10.)
        } else {
            (cx, cy + 49.)
        };
        let label = bound.to_string().replace('-', "−");
        write!(svg,r#"<path transform="translate({cx} {cy})" d="M0 -14L14 0L0 14L-14 0Z" stroke="white" stroke-width="2"/>
<g transform="translate({tx} {ty})">
<rect x="-41" y="-19" width="82" height="27" fill="white"/>
<text font-size="22">({x}, {label})</text></g>
<text y="632" font-size="22">Integer {k}</text>
<text y="699">{}</text>
<text y="729">{}</text></g>"#,captions[i][0],captions[i][1]).unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: INTEGERS.len() * anchors.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
