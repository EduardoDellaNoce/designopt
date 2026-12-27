//! See a random local start change which box StoGO splits next.
//!
//! Stochastic global optimization (StoGO) first samples the supplied point at zero.
//! It divides the interval [-1, 1] there. Each half gets a midpoint sample and
//! a local search from one uniform random start.
//!
//! Each midpoint m lies half a unit from either end of its box. If the slope
//! magnitude never exceeds M, the merit cannot fall below `f(m) - 0.5 M`.
//! StoGO uses the largest slope magnitude sampled at m and at the starts of
//! local steps. StoGO splits the box with the lower heuristic estimate first.
//! Here the right start changes the order. Both searches miss a steep drop
//! near the left endpoint. This example checks the estimates against the
//! recorded steps and evaluates the missed endpoint separately.
//! For x <= -0.75 the drop adds at least 3 to the slope. The other terms
//! add at least -2.2. For larger x the drop costs at most 0.25, and
//! x²(1 - 0.2x) + 0.4x >= -0.3. Thus the left endpoint minimizes the merit.
//! See [`designopt_point::stogo`] for the method.
//!
//! To inspect the split, compare `gradient_limits` in `result.history[1..3]`
//! with the slopes at the two midpoints. Then check `result.history[3].parent_iteration`.
//!
//! Which later box visit first finds the lower endpoint?
//! Run `cargo run -p designopt-examples --bin stogo` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions,
    gradient_views::{recorded_path, show_path},
    population_views::check_best,
    say,
};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::stogo::{StogoIteration, StogoOptions, StogoResult, stogo};
use designopt_point::workflow::{PointProblem, SolverDetails};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Add a smooth drop to the left of the first child midpoint.
fn merit(x: f64) -> f64 {
    x * x + 0.4 * x - 0.2 * x.powi(3) - 2. * (-2. * x - 1.).max(0.).powi(3)
}

/// Evaluate the analytic slope without another objective call.
fn slope(x: f64) -> f64 {
    2. * x + 0.4 - 0.6 * x * x + 12. * (-2. * x - 1.).max(0.).powi(2)
}

/// Compare a hypothetical midpoint-only estimate with the recorded priority.
struct Comparison<'a> {
    visit: &'a StogoIteration,
    midpoint_only: f64,
    with_start: f64,
}

/// Recompute the slope magnitudes at the starts of all local steps.
fn check_box<'a>(result: &StogoResult, visit: &'a StogoIteration) -> Result<Comparison<'a>> {
    let ([index], Some(with_start)) = (
        visit.local_run_indices.as_slice(),
        visit.estimated_lower_bound,
    ) else {
        return Err(DesignOptError::Numerical(
            "Expected one local run and a finite box estimate.".into(),
        ));
    };
    let run = &result.local_runs[*index];
    let bounds = &result.local_bounds[*index];
    let SolverDetails::LimitedMemoryBfgs(local) = &run.result.details else {
        return Err(DesignOptError::Numerical(
            "Missing local step history.".into(),
        ));
    };
    let midpoint = (bounds.lower()[0] + bounds.upper()[0]) / 2.;
    let value = merit(midpoint);
    let magnitude = slope(midpoint).abs();
    let local_max = local
        .history
        .iter()
        .map(|step| slope(step.starting_point[0]).abs())
        .fold(0., f64::max);
    let limit = magnitude.max(local_max);
    if !(bounds.lower() == visit.bounds.lower()
        && bounds.upper() == visit.bounds.upper()
        && visit.sample[0] == midpoint
        && visit.sample_value == value
        && visit.sample_gradient[0].abs() == magnitude
        && run.start[0] == visit.starts[[0, 0]]
        && local_max == slope(run.start[0]).abs()
        && visit.gradient_limits[0] == limit
        && (with_start - (value - 0.5 * limit)).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "The midpoint and the steepest local step must reproduce the bound estimate.".into(),
        ));
    }
    Ok(Comparison {
        visit,
        midpoint_only: value - 0.5 * magnitude,
        with_start,
    })
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one StoGO box split.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(merit(x[0]));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![slope(x[0])]);
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    let options = StogoOptions {
        max_iterations: 25,
        starts_per_box: 1,
        // The right start reverses the order while the left start misses the steep drop.
        seed: 6428,
        ..Default::default()
    };
    let result = stogo(&mut problem, &options, Some(&mut gradient), None)?;
    let endpoint = explain_steps(&out, &result)?;

    let evaluate = |x: ArrayView1<'_, f64>| merit(x[0]);
    check_best(
        &out,
        result.point.view(),
        result.objective_value,
        evaluate,
        endpoint,
    )?;
    say!(
        out,
        "Stop {} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    let history = recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(&out, "StoGO", &history, &problem.bounds, evaluate, &[])?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput, result: &StogoResult) -> Result<f64> {
    let [_, left, right, child_a, child_b, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected five box visits.".into(),
        ));
    };
    let best = child_b.objective_value;
    let left = check_box(result, left)?;
    let right = check_box(result, right)?;
    let endpoint = merit(-1.);
    if !(result.status == OptimizationStatus::MaxIterations
        && left.visit.sample[0] == -0.5
        && right.visit.sample[0] == 0.5
        && left.midpoint_only < right.midpoint_only
        && right.with_start < left.with_start
        && child_a.parent_iteration == Some(right.visit.iteration)
        && child_b.parent_iteration == child_a.parent_iteration
        && child_a.bounds.upper()[0] == 0.5
        && child_b.bounds.lower()[0] == 0.5
        && endpoint < left.with_start.min(best))
    {
        return Err(DesignOptError::Numerical(
            "The right box must split while the better left endpoint goes unseen.".into(),
        ));
    }
    for (name, comparison) in [("Left", &left), ("Right", &right)] {
        let visit = comparison.visit;
        say!(
            out,
            "{name} midpoint alone gives {:.3}. With a start at {:.3}, the bound estimate is {:.3} - 0.5 × {:.3} ≈ {:.3}.",
            comparison.midpoint_only,
            visit.starts[[0, 0]],
            visit.sample_value,
            visit.gradient_limits[0],
            comparison.with_start
        );
    }
    say!(
        out,
        "The right estimate is lower. StoGO splits that box at x = 0.5."
    );
    say!(
        out,
        "Best merit after five visits is {best:.4} at x = {:.4}.",
        child_b.point[0]
    );
    say!(
        out,
        "A separate check gives f(−1) = {endpoint:.2}, below the estimated left bound."
    );
    if out.folder().is_some() {
        out.write_svg("stogo.svg", &decision_svg(&left, &right, endpoint))?;
    }
    Ok(endpoint)
}

/// Use a shared merit scale for the sampled slopes' estimates and the endpoint check.
fn decision_svg(left: &Comparison<'_>, right: &Comparison<'_>, endpoint: f64) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#376da6";
    let gold = "#956300";
    let purple = "#733d80";
    let title = "Why does StoGO split the right box next?";
    let diamond = "M0 -11L11 0L0 11L-11 0Z";
    let number = |value: f64| format!("{value:.3}").replace('-', "−");
    let px = |x: f64| 370. + 250. * x;
    let py = |f: f64| 374. - 117. * f;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="760" viewBox="0 0 1320 760">
<title>{title}</title>
<desc>The steeper slope at the right random start lowers the right estimate. StoGO splits the right box. The missed left endpoint lies below the left estimate.</desc>
<rect width="1320" height="760" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="660" y="46" font-size="32">{title}</text>
<text x="660" y="90" fill="{gray}" font-size="22">Each midpoint <tspan font-style="italic">m</tspan> is 0.5 from both ends of its box. Let <tspan font-style="italic">M</tspan> be the largest sampled slope magnitude in that box.</text>
<text x="660" y="126" font-size="22">Estimated lower bound (heuristic) = <tspan font-style="italic">f</tspan>(<tspan font-style="italic">m</tspan>) − 0.5<tspan font-style="italic">M</tspan></text>
<g text-anchor="start" font-size="19" transform="translate(0 154)">
<circle cx="130" r="8" fill="{blue}"/><text x="151" y="7">Midpoint <tspan font-style="italic">m</tspan></text>
<path d="{diamond}" transform="translate(355 0)" fill="{gold}"/><text x="380" y="7">Local search start <tspan font-style="italic">s</tspan></text>
<path d="M116 30H142" stroke="{purple}" stroke-width="2.7" stroke-dasharray="11 4"/><text x="151" y="37">Bound with start</text>
<path d="M339 30H370" stroke="{gray}" stroke-width="1.8"/><text x="380" y="37">Midpoint-only bound</text>
</g>
<text transform="translate(41 374) rotate(-90)" font-size="23">Merit <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>)</text>
<text x="370" y="587" font-size="23">Design <tspan font-style="italic">x</tspan></text>
<g fill="{gray}">"##
    );
    for tick in [-1., -0.5, 0., 0.5, 1.] {
        let label = format!("{tick:.1}").replace('-', "−");
        let y = py(tick);
        write!(
            svg,
            r##"<path d="M106 {y}H634" stroke="#e1e9f0" stroke-width="1.3"/>
<text x="98" y="{}" text-anchor="end">{label}</text>
<text x="{}" y="558">{label}</text>"##,
            y + 7.,
            px(tick)
        )
        .unwrap();
    }
    write!(
        svg,
        r#"<path d="M370 {}H620" stroke="{gray}" stroke-width="1.8"/>
<rect x="500" y="340" width="135" height="52" fill="white"/>
<text x="565" y="360" font-size="19">Midpoint only</text>
<text x="565" y="385" font-size="19">{}</text>
</g>"#,
        py(right.midpoint_only),
        number(right.midpoint_only)
    )
    .unwrap();
    for (x, label, estimate, color) in [
        (
            left.visit.bounds.upper()[0],
            "First split",
            left.with_start,
            gray,
        ),
        (
            right.visit.sample[0],
            "Next split",
            right.with_start,
            purple,
        ),
    ] {
        let x = px(x);
        write!(
            svg,
            r#"<text x="{x}" y="225" fill="{color}">{label}</text>
<path d="M{x} 238V{}" stroke="{color}" stroke-width="2.5" stroke-dasharray="3 4"/>"#,
            py(estimate)
        )
        .unwrap();
    }
    write!(
        svg,
        r#"<rect x="160" y="414" width="197" height="29" fill="white"/>
<rect x="422" y="427" width="146" height="27" fill="white"/>
<polyline fill="none" stroke="{ink}" stroke-width="3.5" points=""#
    )
    .unwrap();
    for i in 0..=500 {
        let x = f64::from(i) / 250. - 1.;
        write!(svg, "{:.2},{:.2} ", px(x), py(merit(x))).unwrap();
    }
    write!(svg, r##""/>
<circle cx="120" cy="{}" r="6.5" fill="white" stroke="{ink}" stroke-width="3"/>
<text x="136" y="519" text-anchor="start">Missed endpoint <tspan dx="16" font-style="italic">f</tspan>(−1) = {}</text>
<rect x="686" y="298" width="608" height="46" fill="#f4ecf7"/>
<rect x="686" y="500" width="608" height="46" fill="#f4ecf7"/>
<path d="M686 346H1294" stroke="#c6d3de" stroke-width="1.5"/>
<g text-anchor="start">
<text x="698" y="225">Midpoint merit  <tspan font-style="italic">f</tspan>(<tspan font-style="italic">m</tspan>)</text>
<text x="698" y="276">Slope magnitude at <tspan font-style="italic">m</tspan></text>
<text x="698" y="327" fill="{purple}">Midpoint-only bound estimate</text>
<text x="698" y="377">Random local search start <tspan font-style="italic">s</tspan></text>
<text x="698" y="427">Slope magnitude at <tspan font-style="italic">s</tspan></text>
<text x="698" y="477">Largest slope magnitude <tspan font-style="italic">M</tspan></text>
<text x="698" y="529" fill="{purple}">Bound estimate with start</text>
</g>"##, py(endpoint), format!("{endpoint:.2}").replace('-', "−")).unwrap();
    for (column, name, interval, comparison, other) in [
        (1057, "Left", "[−1, 0]", left, right),
        (1209, "Right", "[0, 1]", right, left),
    ] {
        let visit = comparison.visit;
        let start = visit.starts[[0, 0]];
        let x = px(visit.sample[0]);
        let y = py(comparison.with_start);
        let (label_x, line_label) = if comparison.with_start == comparison.midpoint_only {
            (x + 14., format!("{name} (both)"))
        } else {
            (x, name.to_owned())
        };
        write!(
            svg,
            r#"<circle cx="{x}" cy="{}" r="9" stroke="white" stroke-width="2" fill="{blue}"/>
<path transform="translate({} {})" d="{diamond}" fill="{gold}" stroke="white" stroke-width="2"/>
<path d="M{} {y}H{}" stroke="{purple}" stroke-width="2.7" stroke-dasharray="11 4"/>
<text x="{label_x}" y="{}" fill="{purple}">{line_label}<tspan dx="12">{}</tspan></text>
<text x="{column}" y="174">{name} {interval}</text>"#,
            py(visit.sample_value),
            px(start),
            py(merit(start)),
            px(visit.bounds.lower()[0]),
            px(visit.bounds.upper()[0]),
            y + 26.,
            number(comparison.with_start)
        )
        .unwrap();
        let lower_midpoint = comparison.midpoint_only < other.midpoint_only;
        let lower_estimate = comparison.with_start < other.with_start;
        for (row, value, color, lower) in [
            (225, visit.sample_value, blue, false),
            (276, visit.sample_gradient[0].abs(), blue, false),
            (327, comparison.midpoint_only, purple, lower_midpoint),
            (377, start, gold, false),
            (427, slope(start).abs(), gold, false),
            (477, visit.gradient_limits[0], ink, false),
            (529, comparison.with_start, purple, lower_estimate),
        ] {
            let color = if lower {
                write!(
                    svg,
                    r#"<rect x="{}" y="{}" width="79" height="30" fill="{purple}"/>"#,
                    column - 39,
                    row - 21
                )
                .unwrap();
                "white"
            } else {
                color
            };
            write!(
                svg,
                r#"<text x="{column}" y="{row}" fill="{color}">{}</text>"#,
                number(value)
            )
            .unwrap();
        }
    }
    write!(svg, r#"<text x="660" y="653">The right start raises <tspan font-style="italic">M</tspan> from {:.3} to {:.3} and reverses the ranking.</text>
<text x="660" y="693">StoGO splits the right box (lower estimate, dark cell) at its midpoint, <tspan font-style="italic">x</tspan> = 0.5.</text>
<text x="660" y="733" fill="{purple}">The endpoint lies below the left estimate. Sampled slopes cannot certify a minimum.</text>
</g></svg>"#, right.visit.sample_gradient[0].abs(), right.visit.gradient_limits[0]).unwrap();
    SvgPlot {
        svg,
        plotted: 5,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
