//! See why LINCOA can sample outside a linear constraint and step along its boundary.
//!
//! Linearly constrained optimization by quadratic approximation (LINCOA)
//! fits a model to the cost at five initial designs in this example.
//! The cost is `2(x - 1)^2 + 2y^2`. The linear constraint is `x + y <= 0`.
//!
//! The samples one unit to either side of the start determine the curvature
//! along each axis. Along x, the second difference is 8 - 2(2) + 0 = 4.
//! Along y, it is 4 - 2(2) + 4 = 4. Both calculations use an infeasible
//! sample. The cost must be defined there. The first model sets the unknown
//! mixed derivative to zero. This reproduces the cost exactly here.
//!
//! At the start, moving toward the cheapest sample violates the constraint.
//! The active constraint restricts the search to directions along the boundary.
//! On that line, y = -x and the cost is `4(x - 0.5)^2 + 1`. The first
//! trust step reaches its minimum within the trust radius. Each cost contour
//! is a circle around (1, 0). The smallest circle that touches the feasible
//! region gives the solution. See [`designopt_point::lincoa`].
//!
//! Remove the samples with x + y > 0 from decision.svg.
//! Can the remaining costs determine both curvatures?
//! Run `cargo run -p designopt-examples --bin lincoa` from DesignOptRs.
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
use designopt_plotting::style::{BAD_COLOR, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints,
};
use designopt_point::lincoa::{LincoaIteration, LincoaOptions, lincoa};
use designopt_point::programming::LinearConstraints;
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use ndarray::{ArrayView1, array};

fn residuals(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p[0] + p[1]], array![])
}

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    2.0 * (p[0] - 1.0).powi(2) + 2.0 * p[1].powi(2)
}

/// Check the model, the active constraint and the accepted first trial.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Inspect one LINCOA step on a linear boundary.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |p: ArrayView1<'_, f64>| Ok(objective(p));
    let mut rows = LinearConstraints::empty(2);
    rows.inequality_matrix = array![[1., 1.]];
    rows.inequality_rhs = array![0.];
    let mut limits = NonlinearConstraints::from_linear(&mut rows, DEFAULT_CONSTRAINT_TOLERANCE)?;
    let bounds = PointBounds::new(array![-2., -2.], array![2., 2.])?;
    let mut problem = PointProblem::new(&mut cost, bounds.clone(), array![0., 0.].view());
    problem.constraints = Some(&mut limits);
    let options = LincoaOptions {
        retain_model: true,
        ..Default::default()
    };
    let result = lincoa(&mut problem, &options, None)?;
    explain_steps(&out, &result)?;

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
        show_constraint_replay(&out, "LINCOA", &replay, &bounds, objective, residuals)?;
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::interpolation::InterpolationResult<LincoaIteration>,
) -> Result<()> {
    let Some(first) = result.history.first() else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    let at_minimum = |point: ArrayView1<'_, f64>| near(point[0], 0.5) && near(point[1], -0.5);
    if !(result.success
        && at_minimum(result.point.view())
        && result.objective_value.is_some_and(|v| near(v, 1.0)))
    {
        return Err(DesignOptError::Numerical(
            "The solve must reach the minimum at (0.5, -0.5).".into(),
        ));
    }

    let points = first
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let values = first.interpolation_values.as_ref().expect("retained costs");
    let gradient = first.model_gradient.as_ref().expect("retained gradient");
    let hessian = first.model_hessian.as_ref().expect("retained Hessian");
    let expected = [
        (-1., 0., 8.),
        (0., 0., 2.),
        (1., 0., 0.),
        (0., -1., 4.),
        (0., 1., 4.),
    ];
    if !(points.dim() == (5, 2)
        && expected.iter().all(|&(x, y, cost)| {
            points
                .rows()
                .into_iter()
                .zip(values)
                .any(|(point, &value)| near(point[0], x) && near(point[1], y) && near(value, cost))
        })
        && first.model_center.iter().all(|&x| near(x, 0.0))
        && near(gradient[0], -4.)
        && near(gradient[1], 0.)
        && hessian
            .indexed_iter()
            .all(|((i, j), &v)| near(v, if i == j { 4. } else { 0. })))
    {
        return Err(DesignOptError::Numerical(
            "Two infeasible samples must help determine the model curvature.".into(),
        ));
    }
    if !(first.step_kind == "trust-region"
        && first.active_set_changes == 1
        && first
            .trial_point
            .as_ref()
            .is_some_and(|p| at_minimum(p.view()))
        && at_minimum(first.point.view())
        && near(first.objective_value, 1.)
        && first
            .constraints
            .as_ref()
            .is_some_and(|r| near(r.inequality[0], 0.)))
    {
        return Err(DesignOptError::Numerical(
            "The first trust step must reach the minimum on the boundary.".into(),
        ));
    }

    let along_x = objective(array![1., 0.].view()) - 2. * objective(array![0., 0.].view())
        + objective(array![-1., 0.].view());
    say!(
        out,
        "Second difference along x = {along_x}. Recorded curvature {:.1}.",
        hessian[[0, 0]]
    );
    let cheapest = values
        .iter()
        .position(|&v| near(v, 0.))
        .expect("checked sample");
    let target = points.row(cheapest);
    let start = &first.model_center;
    let trial = first.trial_point.as_ref().expect("checked trial");
    let initial = result.initial_objective_value.expect("observed start");
    say!(
        out,
        "The cheapest sample ({:.0}, {:.0}) has cost {:.0}.",
        target[0],
        target[1],
        values[cheapest]
    );
    say!(out, "It violates the linear constraint x + y <= 0.");
    say!(
        out,
        "First step from ({:.0}, {:.0}) to ({:.1}, {:.1}).",
        start[0],
        start[1],
        trial[0],
        trial[1]
    );
    say!(
        out,
        "Feasible minimum at ({:.1}, {:.1}), cost {:.2}.",
        result.point[0],
        result.point[1],
        first.objective_value
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &step_svg(first, cheapest, initial))?;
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

/// Compare the five recorded samples with an enlarged view of the first trust step.
fn step_svg(first: &LincoaIteration, cheapest: usize, initial: f64) -> SvgPlot {
    let points = first
        .interpolation_points
        .as_ref()
        .expect("retained samples");
    let values = first.interpolation_values.as_ref().expect("retained costs");
    let target = points.row(cheapest);
    let center = &first.model_center;
    let trial = first.trial_point.as_ref().expect("checked trial");
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.75);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let [r, g, b] = darker_color(BAD_COLOR, 0.75);
    let red = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "LINCOA samples across the constraint and steps along it";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="780" viewBox="0 0 1200 780">
<title>{title}</title>
<desc>Two infeasible samples help fit the model. Its minimum at (1, 0) violates the constraint. The first trust step follows the boundary from (0, 0) to (0.5, -0.5), reducing the cost from 2 to 1.</desc>
<defs>
<clipPath id="detail"><rect x="698" y="185" width="420" height="420"/></clipPath>
<path id="cross" d="M-11 -6L-6 -11L0 -5L6 -11L11 -6L5 0L11 6L6 11L0 5L-6 11L-11 6L-5 0Z" fill="{red}" stroke="white" stroke-width="2"/>
</defs>
<rect width="1200" height="780" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="600" y="46" font-size="31">{title}</text>
<text x="600" y="96" fill="{gray}" font-size="22">Minimize <tspan font-style="italic">f</tspan> = 2(<tspan font-style="italic">x</tspan> − 1)<tspan dy="-8" font-size="16">2</tspan><tspan dy="8"> + 2</tspan><tspan font-style="italic">y</tspan><tspan dy="-8" font-size="16">2</tspan><tspan dy="8"> with </tspan><tspan font-style="italic">x</tspan> + <tspan font-style="italic">y</tspan> at most 0. The shaded side is feasible.</text>"##
    );

    // Each panel has equal scales in x and y. Both show the same half-plane.
    for (left, title) in [
        (108, "Fit a model to five samples"),
        (698, "The model guides the first step"),
    ] {
        write!(svg,r##"<g transform="translate({left} 185)">
<text x="210" y="-25" font-size="24">{title}</text>
<path d="M0 0V420H420Z" fill="#e1f1eb"/>
<path d="M0 0L420 420" stroke="{ink}" stroke-width="2.7"/>
<path d="M365 396L389 391" stroke="{ink}" stroke-width="1.5"/>
<text x="314" y="403"><tspan font-style="italic">x</tspan> + <tspan font-style="italic">y</tspan> = 0</text>
<text x="210" y="476" font-style="italic" font-size="23">x</text>
<text x="-88" y="216" font-style="italic" font-size="23">y</text>
</g>"##).unwrap();
    }
    let samples = |x: f64, y: f64| (318. + 420. * x / 2.7, 395. - 420. * y / 2.7);
    let scale = 420. / 1.7;
    let detail = |x: f64, y: f64| (698. + scale * (x + 0.32), 185. + scale * (0.32 - y));
    for (tick, label, opposite) in [(-1., "−1", "1"), (0., "0", "0"), (1., "1", "−1")] {
        let (x, y) = samples(tick, -tick);
        write!(svg,r#"<g fill="{gray}"><text x="{x}" y="630">{label}</text><text x="93" y="{}" text-anchor="end">{opposite}</text></g>"#,y+6.).unwrap();
    }
    for (tick, label, opposite) in [(0., "0", "0"), (0.5, "0.5", "−0.5"), (1., "1", "−1")] {
        let (x, y) = detail(tick, -tick);
        write!(svg,r#"<g fill="{gray}"><text x="{x}" y="630">{label}</text><text x="683" y="{}" text-anchor="end">{opposite}</text></g>"#,y+6.).unwrap();
    }
    let (cx, cy) = samples(center[0], center[1]);
    for point in points.rows() {
        let (x, y) = samples(point[0], point[1]);
        if (x, y) == (cx, cy) {
            continue;
        }
        write!(svg,r##"<path d="M{cx} {cy}L{x} {y}" stroke="#708196" stroke-width="2" stroke-dasharray="8 5"/>"##).unwrap();
    }
    for (point, &value) in points.rows().into_iter().zip(values) {
        let (x, y) = samples(point[0], point[1]);
        let color = if point.sum() > DEFAULT_CONSTRAINT_TOLERANCE {
            write!(svg, r##"<use xlink:href="#cross" x="{x}" y="{y}"/>"##).unwrap();
            red.as_str()
        } else {
            write!(
                svg,
                r#"<circle cx="{x}" cy="{y}" r="9" fill="{blue}" stroke="white" stroke-width="2"/>"#
            )
            .unwrap();
            blue
        };
        let (label_x, anchor) = if point[0] == 0. {
            (x + 21., "start")
        } else {
            (x, "middle")
        };
        let label_y = if point[1] == 0. { y - 20. } else { y + 6. };
        write!(svg,r#"<text x="{label_x}" y="{label_y}" text-anchor="{anchor}" fill="{color}">Cost {value:.0}</text>"#).unwrap();
    }

    // The contour through the accepted trial is tangent to the constraint.
    let (tx, ty) = detail(target[0], target[1]);
    let (sx, sy) = detail(center[0], center[1]);
    let (ax, ay) = detail(trial[0], trial[1]);
    let radius = (tx - ax).hypot(ty - ay);
    let length = (ax - sx).hypot(ay - sy);
    let angle = (ay - sy).atan2(ax - sx).to_degrees();
    let cost = first.objective_value;
    let minimum = values[cheapest];
    write!(svg,r##"<circle clip-path="url(#detail)" cx="{tx}" cy="{ty}" r="{radius}" fill="none" stroke="{gray}" stroke-width="2.5"/>
<use xlink:href="#cross" x="{tx}" y="{ty}"/>
<text x="{tx}" y="210" fill="{red}">Infeasible minimum</text>
<text x="{tx}" y="237" fill="{red}">Cost {minimum:.0}</text>
<g transform="translate({sx} {sy}) rotate({angle})">
<path d="M9 0H{}" stroke="white" stroke-width="6.5"/>
<path transform="translate({length} 0)" d="M-8 0L-27 -8V8Z" fill="{green}" stroke="white" stroke-width="2"/>
<path d="M9 0H{}" stroke="{green}" stroke-width="5"/>
</g>
<circle cx="{sx}" cy="{sy}" r="9" fill="{blue}" stroke="white" stroke-width="2"/>
<path transform="translate({ax} {ay})" d="M0 -13L13 0L0 13L-13 0Z" fill="{green}" stroke="white" stroke-width="2"/>
<g fill="{blue}" text-anchor="start">
<text x="726" y="318">Start</text>
<text x="726" y="344">Cost {initial:.0}</text>
</g>
<g fill="{green}" text-anchor="end">
<text x="878" y="435">Feasible minimum</text>
<text x="878" y="461">Cost {cost:.0}</text>
</g>
<path d="M{tx} 386V{}" stroke="{gray}" stroke-width="1.5"/>
<text x="{tx}" y="375" fill="{gray}">Model cost {cost:.0}</text>
<text x="318" y="708">Curvature along <tspan font-style="italic">x</tspan> is 8 − 2(2) + 0 = 4.</text>
<text x="318" y="740">The 0 comes from the infeasible sample at (1, 0).</text>
<text x="908" y="708">The model equals <tspan font-style="italic">f</tspan>. Its minimizer (1, 0) is infeasible.</text>
<text x="908" y="740">Contours below cost 1 miss the feasible region.</text>
</g></svg>"##, length-23.,length-25.,ty+radius-5.).unwrap();
    SvgPlot {
        svg,
        plotted: points.nrows() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
