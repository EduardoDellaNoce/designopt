//! See how reannealing changes the chance of accepting an uphill move.
//!
//! The merit `f(x) = (x² − 1)² + (x + 1)² / 4` has two valleys.
//! The search starts at 1.3, in the right valley. The deeper valley has its
//! minimum at −1, where both terms vanish.
//!
//! Each temperature block holds one trial. Cooling multiplies the temperature
//! by 0.8 after each trial. When the next temperature would fall below 0.08,
//! the search restarts from the best design at the initial temperature.
//! This restart is reannealing. The schedule allows one restart.
//!
//! Trial 13 moves uphill. The figure compares its Metropolis acceptance probability
//! with the probability for the same increase at trial 12's temperature.
//! Only trial 13 tested this move. The next two trials find the deeper valley.
//! Each square marks a rejected move. The current design then stays in place.
//! See [`designopt_point::simulated_annealing`] for the acceptance law.
//!
//! Compare trials 12 and 13. Which temperature makes the same increase more likely?
//! Run `cargo run -p designopt-examples --bin simulated_annealing` from DesignOptRs.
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
use designopt_plotting::style::{BLUE, FONT_FAMILY, PURPLE, darker_color};
use designopt_point::simulated_annealing::{
    SimulatedAnnealingIteration, SimulatedAnnealingOptions, simulated_annealing,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Compare the chances of accepting the same increase before and after the reset.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect an uphill move after reannealing.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |point: ArrayView1<'_, f64>| {
        let x = point[0];
        Ok((x.powi(2) - 1.0).powi(2) + (x + 1.0).powi(2) / 4.0)
    };
    let bounds = PointBounds::new(array![-1.5], array![1.5])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.3].view());
    let options = SimulatedAnnealingOptions {
        seed: 19_628,
        block_size: 1,
        step_scale: 0.42,
        cooling_rate: 0.8,
        reanneal_ratio: 0.08,
        ..Default::default()
    };
    let result = simulated_annealing(&mut problem, &options, None)?;
    explain_steps(&out, &result)?;

    let evaluate = |x: ArrayView1<'_, f64>| (x[0].powi(2) - 1.).powi(2) + (x[0] + 1.).powi(2) / 4.;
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
        "Simulated annealing",
        &history,
        &problem.bounds,
        evaluate,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::simulated_annealing::SimulatedAnnealingResult,
) -> Result<()> {
    let trials = &result.history;
    if result.status != OptimizationStatus::EvaluationsCompleted
        || trials.len() != 24
        || !trials[12].reannealed
    {
        return Err(DesignOptError::Numerical(
            "The illustration requires two cycles of twelve trials.".into(),
        ));
    }
    let before = &trials[11];
    let reset = &trials[12];
    let last = &trials[23];
    let increase = reset.current_objective - before.objective_value;
    if !(before.current_objective == before.objective_value
        && reset.objective_value == before.objective_value
        && reset.acceptance_rate == 1.0
        && increase > 0.0
        && reset.temperature > before.temperature
        && reset.current_point[0] > 0.0
        && trials[13].current_point[0] < 0.0
        && reset.objective_value > trials[13].objective_value
        && trials[13].objective_value > trials[14].objective_value
        && trials[14].objective_value == last.objective_value
        && result.objective_value == Some(last.objective_value)
        && last.objective_value < last.current_objective)
    {
        return Err(DesignOptError::Numerical(
            "Expected an uphill move followed by two improving moves.".into(),
        ));
    }

    // The Metropolis rule uses the same increase for both probabilities.
    let cold = 100.0 * (-increase / before.temperature).exp();
    let warm = 100.0 * (-increase / reset.temperature).exp();
    say!(
        out,
        "The solver accepts an increase of {increase:.3} at trial 13."
    );
    say!(
        out,
        "At trial 12's temperature the chance would be {cold:.1}%. After the reset it is {warm:.1}%."
    );
    say!(
        out,
        "The last merit is {:.3}. The solver returns the best merit of {:.3}.",
        last.current_objective,
        last.objective_value
    );
    if out.folder().is_some() {
        out.write_svg(
            "simulated_annealing.svg",
            &annealing_svg(trials, increase, cold, warm),
        )?;
    }
    Ok(())
}

/// Align the temperature reset and the accepted move on the same trial axis.
fn annealing_svg(
    trials: &[SimulatedAnnealingIteration],
    increase: f64,
    cold: f64,
    warm: f64,
) -> SvgPlot {
    let x = |trial: usize| 95.0 + 37.5 * (trial - 1) as f64;
    let heat = |temperature: f64| 244.0 - 144.0 * temperature;
    let merit = |value: f64| 605.0 - 160.0 * value;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(BLUE);
    let purple = hex(PURPLE);
    let best = hex(darker_color(BLUE, 0.75));
    let current = hex(darker_color(PURPLE, 0.8));
    let ink = "#12283d";
    let gray = "#354861";
    let title = "Reannealing makes an uphill move more likely";
    let before = &trials[11];
    let reset = &trials[12];
    let last = &trials[23];
    let rx = x(reset.iteration);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="680" viewBox="0 0 1000 680">
<title>{title}</title>
<desc>Trial 13 starts a new cooling cycle. The search accepts an uphill move and then finds a deeper valley. The blue curve tracks the lowest merit seen.</desc>
<rect width="1000" height="680" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="500" y="34" font-size="27">{title}</text>
<text x="500" y="65" font-size="19" fill="{gray}">For an increase Δ<tspan font-style="italic">f</tspan>, the Metropolis rule accepts the move with probability exp(<tspan stroke="{gray}" stroke-width="0.65">−</tspan>Δ<tspan font-style="italic">f</tspan> /<tspan font-style="italic">T</tspan>).</text>
<text transform="translate(24 172) rotate(-90)">Temperature <tspan font-style="italic">T</tspan></text>
<text transform="translate(24 453) rotate(-90)">Merit <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>)</text>
<text x="526" y="664">Trial number</text>
<g font-size="16" fill="{gray}">"##
    );
    for (ticks, scale) in [(2, heat as fn(f64) -> f64), (3, merit)] {
        for tick in 0..=ticks {
            let value = f64::from(tick) / 2.0;
            let y = scale(value);
            write!(
                svg,
                r##"<path d="M95 {y}H957.5" stroke="#dce3eb"/>
<text x="76" y="{}" text-anchor="end">{value:.1}</text>"##,
                y + 5.0
            )
            .unwrap();
        }
    }
    for tick in [1, 4, 8, 12, 13, 16, 20, 24] {
        write!(svg, r#"<text x="{}" y="634">{tick}</text>"#, x(tick)).unwrap();
    }
    write!(svg, r##"</g><path d="M{rx} 88V614" stroke="#8998a9" stroke-width="1.6" stroke-dasharray="3 5"/>"##).unwrap();
    for pair in trials.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let (left, right) = (x(a.iteration), x(b.iteration));
        let dash = if b.reannealed {
            r#"stroke-dasharray="6 5""#
        } else {
            ""
        };
        write!(
            svg,
            r#"<path d="M{left} {}L{right} {}" stroke="{ink}" stroke-width="2.6" {dash}/>
<path d="M{left} {}L{right} {}" stroke="{purple}" stroke-width="2.4" stroke-dasharray="6 4"/>
<path d="M{left} {}L{right} {}" stroke="{blue}" stroke-width="3"/>"#,
            heat(a.temperature),
            heat(b.temperature),
            merit(a.current_objective),
            merit(b.current_objective),
            merit(a.objective_value),
            merit(b.objective_value)
        )
        .unwrap();
    }
    for trial in trials {
        let cx = x(trial.iteration);
        let ty = heat(trial.temperature);
        let cy = merit(trial.current_objective);
        let by = merit(trial.objective_value);
        if trial.reannealed {
            for (y, color) in [(ty, ink), (cy, purple.as_str())] {
                write!(svg,r#"<path transform="translate({cx} {y})" d="M0 -10L10 0L0 10L-10 0Z" fill="{color}" stroke="white" stroke-width="1.6"/>"#).unwrap();
            }
        } else {
            write!(svg,r#"<circle cx="{cx}" cy="{ty}" r="5.5" fill="{ink}" stroke="white" stroke-width="1.6"/>"#).unwrap();
            // Each block tests one move. Its acceptance rate gives the decision directly.
            if trial.acceptance_rate == 0.0 {
                write!(svg,r#"<rect x="{}" y="{}" width="13" height="13" fill="white" stroke="{purple}" stroke-width="2.1"/>"#, cx - 6.5, cy - 6.5).unwrap();
            } else {
                write!(svg,r#"<circle cx="{cx}" cy="{cy}" r="6.3" fill="white" stroke="{purple}" stroke-width="2.1"/>"#).unwrap();
            }
        }
        write!(svg, r#"<circle cx="{cx}" cy="{by}" r="4" fill="{blue}"/>"#).unwrap();
    }

    write!(
        svg,
        r##"<g fill="{gray}">
<path d="M448 153 L502 {}" stroke="{gray}" stroke-width="1.5"/>
<text x="361" y="121">If trial 13 used trial 12’s temperature</text>
<text x="361" y="146"><tspan font-style="italic">T</tspan> <tspan stroke="{gray}" stroke-width="0.65">=</tspan> {:.3}, acceptance chance {cold:.1}%</text>
</g>
<path d="M557 100 L701 116" stroke="{ink}" stroke-width="1.5"/>
<text x="815" y="121">Trial 13 after reannealing</text>
<text x="815" y="146"><tspan font-style="italic">T</tspan> <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {}, acceptance chance {warm:.1}%</text>
<g fill="{current}">
<path d="M463 312 L539 {}" stroke="{purple}" stroke-width="1.7"/>
<text x="367" y="286" font-size="20">Accepted uphill move at trial 13</text>
<text x="367" y="312">Merit rises by {increase:.3}</text>
<rect x="614" y="285" width="13" height="13" fill="white" stroke="{purple}" stroke-width="2.1"/>
<text text-anchor="start" x="642" y="297">A square marks a rejected move.</text>
<text text-anchor="start" x="642" y="323">The current merit stays unchanged.</text>
<path d="M282.5 370 V{}" stroke="{purple}" stroke-width="1.7"/>
<text x="282.5" y="360">Current merit</text>
<path d="M880 475 L952 {}" stroke="{purple}" stroke-width="1.7"/>
<text x="824" y="464">Current merit ends at {:.3}</text>
</g>
<g fill="{best}">
<path d="M235 488 L279 {}" stroke="{blue}" stroke-width="1.7"/>
<text x="211" y="509">Best merit so far</text>
<path d="M467 488 L538 {}" stroke="{blue}" stroke-width="1.7"/>
<text x="449" y="509">Best stays at {:.3}</text>
<path d="M478 576 L612 {}" stroke="{blue}" stroke-width="1.7"/>
<text x="409" y="570">Best merit falls to {:.3}</text>
</g></g></svg>"##,
        heat(before.temperature) - 7.0,
        before.temperature,
        reset.temperature,
        merit(reset.current_objective) - 10.0,
        merit(trials[5].current_objective) - 9.0,
        merit(last.current_objective) - 8.0,
        last.current_objective,
        merit(trials[5].objective_value) + 8.0,
        merit(reset.objective_value) + 8.0,
        reset.objective_value,
        merit(trials[14].objective_value) - 2.0,
        last.objective_value,
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
