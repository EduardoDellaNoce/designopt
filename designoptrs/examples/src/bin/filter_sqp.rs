//! See how a stored filter entry can block a cheaper trial.
//!
//! Filter sequential quadratic programming (SQP) minimizes `f = x^2 / 2`
//! on [0, 2] subject to `(1 - x)^2 (1 + x) <= 0`. Only x = 1 is feasible.
//! The left side is nonnegative here, so it equals the violation h.
//!
//! At x = 0 the linearized constraint requires a step of at least one.
//! The first step reaches x = 1 and raises the cost from 0 to 0.5.
//! The filter stores the starting pair (h, f) = (1, 0). At x = 1 the
//! constraint derivative vanishes. The next linearization permits a step
//! back to x = 0.5, where the cost is 0.125 and the violation is 0.375.
//!
//! The trial passes the cost test against x = 1. But it cannot beat the
//! stored cost of zero. It must reduce violation enough relative to the
//! stored value of one. A required decrease of 75% rejects the trial.
//! A requirement of 50% accepts it. These deliberately large margins make
//! the difference visible. Both runs stop after two trials, before a
//! convergence claim. See [`designopt_point::filter_sqp`] for the algorithm.
//!
//! The full run minimizes half the squared distance to (2, 0) on the unit disk.
//! The nearest point (1, 0) has cost 0.5. At (0.5, 0.5) the linearized
//! constraint is x + y <= 1.5. Can the filter accept an infeasible trial?
//! Compare the constraint history with the two short runs in `decision.svg`.
//! Run `cargo run -p designopt-examples --bin filter_sqp` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BAD_COLOR, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::constrained::ConstraintTolerances;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, NonlinearConstraints,
};
use designopt_point::filter_sqp::filter_sqp;
use designopt_point::filter_sqp::{
    FilterEntry, FilterSqpDiagnostics, FilterSqpOptions, filter_sqp_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    ((p[0] - 2.).powi(2) + p[1].powi(2)) / 2.
}

fn circle(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p.dot(&p) - 1.], array![])
}

/// Compare the same trial against two violation limits.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("See how the filter can reject a cheaper trial.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    let start = array![0.5, 0.5];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = FilterSqpOptions::default();
    let result = filter_sqp(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        start.view(),
        &bounds,
        &mut limits,
        &options,
        None,
    )?;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    let trial = diagnostics(first)?;
    let p = &trial.trial_point;
    let linear = p.sum() - 1.5;
    let actual = p.dot(p) - 1.;
    say!(
        out,
        "First disk trial {p:.6}. Linear residual {linear:.3e}. Actual {actual:.6}. Accepted {}.",
        trial.accepted
    );
    if !(linear <= 1e-6 && actual > 0. && trial.accepted) {
        return Err(DesignOptError::Numerical(
            "Expected the first disk trial to leave the true disk.".into(),
        ));
    }

    let point = result.point.view();
    let residual = point.dot(&point) - 1.;
    let error = cost(point) - 0.5;
    let distance = (point[0] - 1.).hypot(point[1]);
    say!(
        out,
        "{} after {} iterations and {} objective evaluations. Final design {:.9}.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        point
    );
    say!(
        out,
        "Circle residual {residual:.3e}. Cost minus 0.5 {error:.3e}. Distance to (1, 0) {distance:.3e}."
    );
    if !(result.success && residual <= 1e-6 && distance < 2e-6 && error.abs() < 2e-6) {
        return Err(DesignOptError::Numerical(format!(
            "Expected the closest point (1, 0) on the disk. {}",
            result.message
        )));
    }
    show_constrained(
        &out,
        "Filter sequential quadratic programming",
        &result,
        start.view(),
        &bounds,
        cost,
        circle,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let decisions = [solve(0.75)?, solve(0.50)?];
    let start = decisions[0].start;
    say!(
        out,
        "The first step reaches x = {:.0}. The filter stores the start with violation {:.0} and cost {:.0}.",
        decisions[0].first.trial_point[0],
        start.violation,
        start.objective
    );
    for d in &decisions {
        let trial = &d.trial;
        let verdict = if trial.accepted { "accepts" } else { "rejects" };
        say!(
            out,
            "A {:.0}% decrease requires violation at most {:.2}. The filter {verdict} x = {:.1} with cost {:.3} and violation {:.3}.",
            100. * d.reduction,
            d.limit,
            trial.trial_point[0],
            trial.trial_objective,
            trial.trial_violation
        );
    }
    say!(
        out,
        "Both runs stop at the two-trial limit without a convergence claim."
    );
    if out.folder().is_some() {
        out.write_svg("decision.svg", &comparison_svg(&decisions))?;
    }
    Ok(())
}

struct Decision {
    reduction: f64,
    limit: f64,
    start: FilterEntry,
    first: FilterSqpDiagnostics,
    trial: FilterSqpDiagnostics,
}

fn diagnostics(record: &ConstrainedIteration) -> Result<FilterSqpDiagnostics> {
    let Some(ConstrainedDiagnostics::FilterSqp(step)) = record.diagnostics.as_deref() else {
        return Err(DesignOptError::Numerical("Missing filter decision.".into()));
    };
    Ok(step.clone())
}

/// Check that only the stored entry can block the second trial.
fn solve(reduction: f64) -> Result<Decision> {
    let options = FilterSqpOptions {
        common: ConstrainedOptions {
            max_iterations: 2,
            ..Default::default()
        },
        violation_reduction: reduction,
        ..Default::default()
    };
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) / 2.);
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![(1. - x[0]).powi(2) * (1. + x[0])], array![])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[(x[0] - 1.) * (3. * x[0] + 1.)]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let result = filter_sqp_with_callbacks(
        &mut cost,
        array![0.].view(),
        &PointBounds::new(array![0.], array![2.])?,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    let ([first, trial], &[start]) = (result.history.as_slice(), result.filter_entries.as_slice())
    else {
        return Err(DesignOptError::Numerical(
            "Expected two trials and one stored pair.".into(),
        ));
    };
    let first = diagnostics(first)?;
    let trial = diagnostics(trial)?;
    let near = |a: f64, b: f64| (a - b).abs() < 1e-10;
    if !(first.accepted
        && first.step_type == "h"
        && near(first.starting_point[0], 0.)
        && near(first.trial_point[0], 1.)
        && near(first.trial_objective, 0.5)
        && near(first.trial_violation, 0.)
        && near(start.violation, 1.)
        && near(start.objective, 0.))
    {
        return Err(DesignOptError::Numerical(
            "The first step must reach x = 1 and store the starting pair.".into(),
        ));
    }
    let limit = (1. - reduction) * start.violation;
    if !(trial.step_type == "f"
        && near(trial.trial_point[0], 0.5)
        && near(trial.trial_objective, 0.125)
        && near(trial.trial_violation, 0.375)
        && trial
            .reduction_ratio
            .is_some_and(|ratio| ratio > options.sigma)
        && trial.accepted == (trial.trial_violation <= limit)
        && near(result.point[0], if trial.accepted { 0.5 } else { 1. })
        && result.status == OptimizationStatus::MaxIterations
        && !result.success)
    {
        return Err(DesignOptError::Numerical(
            "The stored violation limit must decide the second trial at x = 0.5.".into(),
        ));
    }
    Ok(Decision {
        reduction,
        limit,
        start,
        first,
        trial,
    })
}

/// Keep identical scales so only the filter limit and its decision change.
fn comparison_svg(decisions: &[Decision; 2]) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let title = "Why the filter can reject a cheaper trial";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="750" viewBox="0 0 1200 750">
<title>{title}</title>
<desc>The trial at x = 0.5 reduces violation by 62.5% from the stored start. It falls outside the shaded strip for a 75% requirement and inside it for 50%.</desc>
<rect width="1200" height="750" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="600" y="48" font-size="32">{title}</text>
<text x="600" y="108" fill="{gray}">Minimize <tspan font-style="italic">f</tspan> = <tspan font-style="italic">x</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8">/2 with </tspan><tspan font-style="italic">h</tspan> = (1 − <tspan font-style="italic">x</tspan>)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8">(1 + </tspan><tspan font-style="italic">x</tspan>) at most 0 on [0, 2].</text>
<text x="600" y="134" fill="{gray}">No trial can beat the stored cost of zero. Only trials in the shaded strip can pass.</text>"##
    );
    let project = |h: f64, f: f64| (425. * h, 322. - 560. * f);
    for (left, d) in [115, 709].into_iter().zip(decisions) {
        let (sx, sy) = project(d.start.violation, d.start.objective);
        let (fx, fy) = project(d.first.trial_violation, d.first.trial_objective);
        let (tx, ty) = project(d.trial.trial_violation, d.trial.trial_objective);
        let boundary = project(d.limit, 0.).0;
        let diamond = "M0 -14L14 0L0 14L-14 0Z";
        let cross = "M-11 -6L-6 -11L0 -5L6 -11L11 -6L5 0L11 6L6 11L0 5L-6 11L-11 6L-5 0Z";
        let (verdict, symbol, marker, label_x, base) = if d.trial.accepted {
            ("Accepted", "&lt;", diamond, tx - 22., GOOD_COLOR)
        } else {
            ("Rejected", "&gt;", cross, tx + 22., BAD_COLOR)
        };
        let [r, g, b] = darker_color(base, 0.75);
        let color = format!("#{r:02x}{g:02x}{b:02x}");
        write!(svg, r##"<g transform="translate({left} 220)">
<text x="222" y="-20" font-size="24">Require {:.0}% less violation than at start</text>
<rect width="{boundary}" height="322" fill="#e1f1eb"/>
<path d="M{boundary} 0V322" stroke="#27654b" stroke-width="2.4" stroke-dasharray="8 4"/>
<text x="{}" y="86" text-anchor="start" fill="#205a42" font-size="20">Limit {:.2}</text>
<path d="M0 0V322H444" fill="none" stroke="{gray}" stroke-width="1.5"/>
<text x="222" y="378">Constraint violation <tspan font-style="italic">h</tspan></text>
<text transform="translate(-74 161) rotate(-90)">Cost <tspan font-style="italic">f</tspan></text>
<text x="222" y="433" font-size="24" fill="{color}">{verdict}<tspan dx="22">{:.3} {symbol} {:.2}</tspan></text>"##,
            d.reduction * 100., boundary + 10., d.limit, d.trial.trial_violation, d.limit).unwrap();
        for tick in 0..=4 {
            let h = f64::from(tick) / 4.;
            let f = h / 2.;
            let (x, y) = project(h, f);
            write!(
                svg,
                r#"<g fill="{gray}" font-size="19"><text x="{x}" y="352">{h:.2}</text></g>"#
            )
            .unwrap();
            if tick % 2 == 0 {
                write!(svg,r#"<text x="-18" y="{}" text-anchor="end" fill="{gray}" font-size="19">{f:.2}</text>"#, y + 6.).unwrap();
            }
        }
        // The rejected proposal has a dashed shaft and a cross at its tip.
        for (x, y, dx, dy, stroke, dashed) in [
            (sx, sy, fx - sx, fy - sy, blue, false),
            (fx, fy, tx - fx, ty - fy, color.as_str(), !d.trial.accepted),
        ] {
            let angle = dy.atan2(dx).to_degrees();
            let length = dx.hypot(dy);
            let shaft = length - 28.;
            let pattern = if dashed {
                r#"stroke-dasharray="14 8""#
            } else {
                ""
            };
            write!(svg, r#"<g transform="translate({x} {y}) rotate({angle})">
<path d="M12 0H{shaft}" stroke="white" stroke-width="7"/>
<path d="M12 0H{shaft}" stroke="{stroke}" stroke-width="3.8" {pattern}/>
<path transform="translate({length} 0)" d="M-15 0L-31 -8V8Z" fill="{stroke}" stroke="white" stroke-width="2" stroke-linejoin="round"/>
</g>"#).unwrap();
        }
        write!(svg, r#"<g stroke="white" stroke-width="2">
<circle cx="{sx}" cy="{sy}" r="10" fill="{ink}"/>
<path transform="translate({fx} {fy})" d="{diamond}" fill="{blue}"/>
<path transform="translate({tx} {ty})" d="{marker}" fill="{color}"/>
</g>
<g font-size="19">
<text x="{}" y="{}" text-anchor="end">Stored start<tspan dx="12" font-style="italic">x</tspan> = {:.0}</text>
<text x="{}" y="{}" text-anchor="start" fill="{blue}">Current<tspan x="24" dy="21" font-style="italic">x</tspan> = {:.0}</text>
<text x="{label_x}" y="{}" fill="{color}">Trial<tspan dx="12" font-style="italic">x</tspan> = {:.1}</text>
</g></g>"#, sx - 42., sy - 11., d.first.starting_point[0], fx + 24., fy - 22., d.first.trial_point[0], ty + 32., d.trial.trial_point[0]).unwrap();
    }
    let d = &decisions[0];
    let decrease = 100. * (1. - d.trial.trial_violation / d.start.violation);
    write!(svg, r#"<text x="600" y="721" font-size="20">Cost falls from {:.1} at the current point to {:.3}. Violation is {decrease:.1}% below the stored start.</text>
</g></svg>"#, d.first.trial_objective, d.trial.trial_objective).unwrap();
    SvgPlot {
        svg,
        plotted: 6,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
