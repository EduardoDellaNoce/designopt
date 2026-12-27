//! See how basin hopping can accept a higher minimum and keep the lower one.
//!
//! The cost has two wells. Local descent on either side of the peak leads to
//! the minimum on that side. The dashed stairs show these ideal minimum costs.
//! The stationary peak at zero belongs to neither stair.
//!
//! A random step moves the local search into the right well. The Metropolis
//! test compares the two minima. For an increase Δf and positive temperature T,
//! it accepts when a uniform draw falls below exp(−Δf / T). The accepted endpoint
//! becomes the current design. The search returns the best endpoint seen.
//! The hop limit gives no global certificate.
//! See [`designopt_point::basin_hopping`] for the algorithm.
//!
//! When does the current point return to the left well after the first hop?
//! Run `cargo run -p designopt-examples --bin basin_hopping` from DesignOptRs.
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
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::basin_hopping::{BasinHoppingOptions, BasinHoppingResult, basin_hopping};
use designopt_point::workflow::{PointProblem, SolverDetails};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use rand::Rng;

/// Join two quartic wells with different depths at the same peak.
fn cost(x: f64) -> f64 {
    let floor = if x < 0.0 { 0.0 } else { 1.0 };
    floor + (3.0 - floor) * ((x / 4.0).powi(2) - 1.0).powi(2)
}

/// Take one hop and verify the random draw against the two observed minimum costs.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one uphill hop between two wells.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(cost(x[0]));
    let bounds = PointBounds::new(array![-5.5], array![5.5])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![-4.0].view());
    let options = BasinHoppingOptions {
        max_iterations: 12,
        step_size: 8.0,
        temperature: 1.0,
        seed: 123,
        ..Default::default()
    };
    let result = basin_hopping(&mut problem, &options, None)?;
    explain_steps(&out, &options, &result)?;

    let evaluate = |x: ArrayView1<'_, f64>| cost(x[0]);
    check_best(
        &out,
        result.point.view(),
        result.objective_value,
        evaluate,
        0.,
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
    show_path(
        &out,
        "Basin hopping",
        &history,
        &problem.bounds,
        evaluate,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &BasinHoppingOptions,
    result: &BasinHoppingResult,
) -> Result<()> {
    let ([first, second, ..], [hop, ..]) =
        (result.local_runs.as_slice(), result.history.as_slice())
    else {
        return Err(DesignOptError::Numerical(result.message.clone()));
    };
    let SolverDetails::LimitedMemoryBfgs(local) = &second.result.details else {
        return Err(DesignOptError::Numerical(
            "Expected a limited-memory local solve.".into(),
        ));
    };
    let (Some(low), Some(cost_before)) = (result.objective_value, local.initial_objective_value)
    else {
        return Err(DesignOptError::Numerical(
            "Both wells need a finite observation.".into(),
        ));
    };
    let mut path = vec![(second.start[0], cost_before)];
    path.extend(
        local
            .history
            .iter()
            .map(|step| (step.point[0], step.objective_value)),
    );
    if !(result.status == OptimizationStatus::MaxIterations
        && first.result.success
        && second.result.success
        && result.best_run_index == Some(0)
        && result.point == first.result.point
        && (result.point[0] + 4.0).abs() < 1e-6
        && low.abs() < 1e-10
        && hop.point == second.result.point
        && (hop.point[0] - 4.0).abs() < 1e-6
        && (hop.trial_objective_value - 1.0).abs() < 1e-10
        && path.len() >= 5
        && path[2].0 < hop.point[0]
        && hop.point[0] < path[3].0
        && path[4].0 < hop.point[0])
    {
        return Err(DesignOptError::Numerical(
            "The hop must end on the right and keep the left minimum as best.".into(),
        ));
    }

    // Replay the displacement first. The next draw decides whether to accept the hop.
    let mut replay = result.initial_rng_state.clone();
    let trial = result.initial_point[0] + options.step_size * (2.0 * replay.random::<f64>() - 1.0);
    let draw = replay.random::<f64>();
    let increase = hop.trial_objective_value - low;
    let probability = hop.acceptance_probability;
    if !(trial == second.start[0]
        && 0.0 < trial
        && trial < hop.point[0]
        && (probability - (-increase / options.temperature).exp()).abs() < 1e-12
        && draw < probability
        && hop.accepted)
    {
        return Err(DesignOptError::Numerical(
            "The replayed trial and draw must explain the accepted hop.".into(),
        ));
    }
    say!(out, "Trial at x = {trial:.2}, cost {cost_before:.2}.");
    say!(
        out,
        "Local minimum at x = {:.2}, cost {:.2}.",
        hop.point[0],
        hop.objective_value
    );
    say!(
        out,
        "The solver accepts the hop because the uniform draw {draw:.3} is below the acceptance probability {probability:.3}."
    );
    say!(
        out,
        "The start at x = {:.2}, cost {low:.2}, stays best after the hop.",
        result.point[0]
    );
    if out.folder().is_some() {
        out.write_svg(
            "basin_hopping.svg",
            &hop_svg(result, &path, draw, options.temperature),
        )?;
    }
    Ok(())
}

/// Draw all local steps. Mark only the first three to keep nearby endpoints distinct.
fn hop_svg(
    result: &BasinHoppingResult,
    path: &[(f64, f64)],
    draw: f64,
    temperature: f64,
) -> SvgPlot {
    let hop = &result.history[0];
    let x = |p: f64| 547.0 + 81.0 * p;
    let y = |f: f64| 525.0 - 107.0 * f;
    let low = result.objective_value.expect("checked best cost");
    let high = hop.objective_value;
    let (left, right) = (x(result.point[0]), x(hop.point[0]));
    let (bottom, top) = (y(low), y(high));
    let (trial, cost_before) = path[0];
    let (tx, ty) = (x(trial), y(cost_before));
    let ink = "#12283d";
    let blue = "#23588b";
    let purple = "#91245f";
    let [r, g, b] = darker_color(GOOD_COLOR, 0.78);
    let green = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "Basin hopping can accept a higher minimum";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="758" viewBox="0 0 1040 758">
<title>{title}</title>
<desc>The random step crosses the peak. Local descent reaches the higher minimum on the right. The accepted hop changes the current design. The left minimum remains best.</desc>
<rect width="1040" height="758" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="19">
<text x="520" y="36" font-size="29">{title}</text>
<text x="520" y="68" fill="#354861">The dashed stairs show the cost after local minimization on each side of the peak.</text>
<text x="547" y="649">Design <tspan font-style="italic">x</tspan></text>
<text transform="translate(30 365) rotate(-90)">Cost</text>
<g font-size="17">"##
    );
    for tick in -5..=5 {
        let label = tick.to_string().replace('-', "−");
        write!(
            svg,
            r#"<text x="{}" y="617">{label}</text>"#,
            x(f64::from(tick))
        )
        .unwrap();
    }
    for tick in 0..=3 {
        write!(
            svg,
            r#"<text x="73" y="{}">{tick}</text>"#,
            y(f64::from(tick)) + 6.0
        )
        .unwrap();
    }
    svg.push_str(r##"</g><polyline fill="none" stroke="#74849a" stroke-width="3" points=""##);
    for i in -275..=275 {
        let p = f64::from(i) / 50.0;
        write!(svg, "{:.2},{:.2} ", x(p), y(cost(p))).unwrap();
    }
    write!(
        svg,
        r##""/>
<text x="143" y="221" fill="#435770">Cost <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>)</text>
<path d="M136 232 L{} {}" stroke="#74849a" stroke-width="1.5"/>
<path d="M{} {bottom} H547 M547 {top} H{}" fill="none" stroke="{blue}" stroke-width="3" stroke-dasharray="11 7"/>
<g fill="white" stroke="{blue}" stroke-width="2">
<circle cx="547" cy="{bottom}" r="5"/>
<circle cx="547" cy="{top}" r="5"/>
</g>
<path d="M547 {top} m0 10 V{}" stroke="{blue}" stroke-width="1.7"/>
<path d="M547 {top} m0 8 l-5 12 h10 Z M547 {bottom} m0 -8 l-5 -12 h10 Z" fill="{blue}"/>
<text x="528" y="478" text-anchor="end" fill="{blue}">Δ<tspan font-style="italic">f</tspan> = {:.0}</text>"##,
        x(-5.45), y(cost(-5.45)), x(-5.5), x(5.5), bottom - 10.0, high - low
    ).unwrap();

    // The dashed arc connects observations. Only the local polyline represents iterates.
    write!(
        svg,
        r#"<g fill="{purple}">
<path d="M{left} {bottom} C250 72 565 76 {} {}" stroke="{purple}" stroke-width="2.5" stroke-dasharray="10 7" fill="none" opacity="0.76"/>
<path transform="translate({tx} {ty}) rotate(62)" d="M-14 0 L-31 -6 V6 Z"/>
<text x="460" y="116">Random step</text>
<text x="730" y="164" text-anchor="start">Trial before minimization<tspan x="730" dy="26"><tspan font-style="italic">x</tspan> = {trial:.2}, cost {cost_before:.2}</tspan></text>
<path d="M721 193 L{tx} {ty}" stroke="{purple}" stroke-width="1.6"/>
</g>
<polyline stroke="{green}" stroke-width="3.5" fill="none" points=""#,
        tx - 10.0, ty - 19.0
    ).unwrap();
    for &(p, f) in path {
        write!(svg, "{:.2},{:.2} ", x(p), y(f)).unwrap();
    }
    let (ax, ay) = (x(path[1].0), y(path[1].1));
    let (dx, dy) = (x(path[2].0) - ax, y(path[2].1) - ay);
    write!(
        svg,
        r#""/>
<rect x="{}" y="{}" width="15" height="15" stroke="{purple}" stroke-width="3" fill="white"/>
<g fill="{green}">
<text x="806" y="295" text-anchor="start">Local solve steps</text>
<path d="M796 293 L{ax} {ay}" stroke="{green}" stroke-width="1.6"/>
<path transform="translate({} {}) rotate({})" d="M0 0 L-16 -6 V6 Z"/>"#,
        tx - 7.5,
        ty - 7.5,
        ax + 0.62 * dx,
        ay + 0.62 * dy,
        dy.atan2(dx).to_degrees()
    )
    .unwrap();
    for (index, &(p, f)) in path[1..=3].iter().enumerate() {
        let (cx, cy) = (x(p), y(f));
        let (dx, dy) = [(-19., 16.), (-16., 21.), (0., -15.)][index];
        write!(
            svg,
            r#"<circle cx="{cx}" cy="{cy}" r="5" stroke="white" stroke-width="1.4"/>
<text x="{}" y="{}">{}</text>"#,
            cx + dx,
            cy + dy,
            index + 1
        )
        .unwrap();
    }
    write!(
        svg,
        r##"<circle cx="{right}" cy="{top}" r="9" stroke="white" stroke-width="2"/>
<text x="{right}" y="456">Local minimum at <tspan font-style="italic">x</tspan> = {:.0}, cost {high:.0}</text>
<text x="{right}" y="482">Accepted as the current design</text>
</g>
<g fill="{blue}">
<path transform="translate({left} {bottom})" d="M0 -12 L12 0 L0 12 L-12 0 Z" stroke="white" stroke-width="2"/>
<text x="{left}" y="559">Start at <tspan font-style="italic">x</tspan> = −{:.0}, cost {low:.0}</text>
<text x="{left}" y="585">Still best after the hop</text>
</g>
<path d="M80 670 H990" stroke="#d3dae2" stroke-width="1.5"/>
<text x="520" y="703" font-size="21">At <tspan font-style="italic">T</tspan> = {temperature}, the acceptance probability is exp(−Δ<tspan font-style="italic">f</tspan> /<tspan font-style="italic">T</tspan>) = {:.3}.</text>
<text x="520" y="733" font-size="21">The uniform draw {draw:.3} from [0, 1) is smaller, so the solver accepts the hop.</text>
</g></svg>"##,
        hop.point[0], -result.point[0], hop.acceptance_probability
    ).unwrap();
    SvgPlot {
        svg,
        plotted: path.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
