//! See why tree disagreement gives a trial a positive expected improvement.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin random_forest_optimization`.
//! A plain run saves `Console Output.txt` and `random_forest_optimization.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! Minimize `f(x) = 3.5 + (x − 1)² / 2` over the integers from 0 to 4.
//! The starting designs cost 4 at x = 0 and 8 at x = 4. Each tree draws
//! two observations with replacement. A tree that draws both designs splits
//! at x = 2. A tree that draws one design twice predicts its cost everywhere.
//!
//! The candidates x = 1 and x = 2 lie on the same side of each split.
//! They tie for the highest score. The search selects x = 1 first.
//! Two trees predict 4 there and two predict 8. Their mean is 6 and
//! their population standard deviation is 2. No tree predicts a cost below 4.
//! The normal distribution with this mean and spread assigns some probability
//! to lower costs. The forest uses this approximation to score the trial.
//!
//! For a possible cost c, the gain is `max(4 − c, 0)`. Averaging this gain
//! under the normal distribution gives the expected improvement. A fixed
//! prediction of 6 gives no gain. With a standard deviation of 2 the expected
//! gain is about 0.167. The measured gain is 0.5.
//! See [`designopt_point::random_forest_optimization`] for the method.

//!
//! The full search minimizes (2x - 1.25)² on [0, 1]. Its minimum is zero at 0.625.
//! Only selected trials add observations. The dashboard follows the best measured cost.
//! Try four trees again. How much does their uncertainty change?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::TAU;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::random_forest_optimization::{
    RandomForestOptions, random_forest_optimization,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Fit four trees and compare the expected and observed gains of one trial.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect a random forest's expected improvement.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    use designopt_point::trajectory::RetainedTrajectory;
    let domain = PointBounds::new(array![0.], array![1.])?;
    let bowl = |x: ArrayView1<'_, f64>| (2. * x[0] - 1.25).powi(2);
    let mut measure = |x: ArrayView1<'_, f64>| Ok(bowl(x));
    let mut search = PointProblem::new(&mut measure, domain.clone(), array![0.].view());
    search.initial_design = array![[0.], [0.5], [1.]];
    let controls = RandomForestOptions {
        initial_evaluations: 3,
        seed: 18,
        max_evaluations: 18,
        ..Default::default()
    };
    let full = random_forest_optimization(&mut search, &controls, None)?;
    let measured = bowl(full.point.view());
    let best = full
        .observed_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if full.objective_value != Some(best) || measured != best || best >= 0.0625 {
        return Err(DesignOptError::Numerical(
            "The best observation must improve the starting cost.".into(),
        ));
    }
    say!(
        out,
        "Full search {}   {} evaluations   {} model fits   {} scored candidates",
        full.status.as_str(),
        full.counts.objective,
        full.model_fits,
        full.acquisition_rows
    );
    say!(
        out,
        "Best observed x = {:.6} with cost {best:.6}. Distance to 0.625 = {:.5}.",
        full.point[0],
        (full.point[0] - 0.625).abs()
    );
    designopt_examples::gradient_views::show_path(
        &out,
        "Random forest search",
        &full.trajectory(),
        &domain,
        bowl,
        &[],
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(3.5 + (x[0] - 1.).powi(2) / 2.);
    let bounds = PointBounds::new(array![0.], array![4.])?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![0.].view());
    problem.initial_design = array![[0.], [4.]];
    problem.integer_variables.push(0);
    let options = RandomForestOptions {
        initial_evaluations: 2,
        n_trees: 4,
        max_evaluations: 3,
        seed: 4,
        ..Default::default()
    };
    let result = random_forest_optimization(&mut problem, &options, None)?;
    let [trial] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The budget must allow exactly one trial after initialization.".into(),
        ));
    };
    let (Some(mean), Some(deviation), Some(expected)) = (
        trial.predicted_mean,
        trial.predicted_standard_deviation,
        trial.expected_improvement,
    ) else {
        return Err(DesignOptError::Numerical(
            "Missing forest prediction.".into(),
        ));
    };
    if mean != 6. || deviation != 2. {
        return Err(DesignOptError::Numerical(
            "The four trees must split evenly between costs 4 and 8.".into(),
        ));
    }
    if !(result.observed_values == array![4., 8., 3.5]
        && trial.trial_point[0] == 1.
        && result.objective_value == Some(trial.trial_value)
        && trial.trial_value == 3.5
        && result.counts.objective == 3
        && result.status == OptimizationStatus::MaxEvaluations
        && !result.success)
    {
        return Err(DesignOptError::Numerical(
            "The last evaluation must lower the cost to 3.5 at x = 1.".into(),
        ));
    }
    let best = result.observed_values[0].min(result.observed_values[1]);
    let density = |c: f64| {
        let z = (c - mean) / deviation;
        (-0.5 * z * z).exp() / (deviation * TAU.sqrt())
    };
    // Sum midpoint rectangles for both shaded areas. Extend the integral
    // beyond the plotted range to include the small left tail.
    let lower = mean - 9. * deviation;
    let width = (best - lower) / 20_000.;
    let mut probability = 0.;
    let mut gain = 0.;
    for i in 0..20_000 {
        let c = lower + (f64::from(i) + 0.5) * width;
        let mass = density(c) * width;
        probability += mass;
        gain += (best - c) * mass;
    }
    if !expected.is_finite() || (gain - expected).abs() > 1e-8 {
        return Err(DesignOptError::Numerical(
            "The weighted area must match the forest's expected improvement.".into(),
        ));
    }
    let chance = 100. * probability;
    let x = trial.trial_point[0];
    let observed = trial.trial_value;
    say!(
        out,
        "The starting designs cost 4 and 8. The best cost is {best}."
    );
    say!(
        out,
        "At x = {x} the mean is {mean}. The standard deviation is {deviation}."
    );
    say!(
        out,
        "The normal approximation puts {chance:.1}% below {best}."
    );
    say!(
        out,
        "Each tree sends x = 1 and x = 2 to the same leaf. Both have expected gain {expected:.3}."
    );
    say!(
        out,
        "The trial costs {observed}. The gain is {}.",
        best - observed
    );
    say!(
        out,
        "The run stopped at the budget of {} evaluations.",
        result.counts.objective
    );
    if out.folder().is_some() {
        let figure = improvement_svg(&density, best, chance, expected, observed);
        out.write_svg("random_forest_optimization.svg", &figure)?;
    }
    Ok(())
}

/// Use the same cost scale to show how weighting the density changes the area.
fn improvement_svg(
    density: &impl Fn(f64) -> f64,
    best: f64,
    chance: f64,
    expected: f64,
    observed: f64,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let green = "#146340";
    let title = "Why test a design with a predicted cost of 6 when 4 is best so far?";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="810" viewBox="0 0 1400 810">
<title>{title}</title>
<desc>The normal model gives a {chance:.1}% chance of beating {best}. Weighting its density by each possible gain gives an expected improvement of {expected:.3}. The trial costs {observed}.</desc>
<rect width="1400" height="810" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="22">
<text x="700" y="52" font-size="34">{title}</text>
<text x="700" y="95" fill="{gray}">Minimize 3.5 + (<tspan font-style="italic">x</tspan> − 1)<tspan dy="-8" font-size="16">2</tspan><tspan dy="8">/2 over integers from 0 to 4. The starting costs are 4 at <tspan font-style="italic">x</tspan> = 0 and 8 at <tspan font-style="italic">x</tspan> = 4.</tspan></text>
<text x="700" y="128" fill="{gray}">At <tspan font-style="italic">x</tspan> = 1, two trees predict 4 and two predict 8. The random forest gives a mean of 6 and a standard deviation of 2.</text>"##
    );
    let cost_x = |c: f64| 30. * (c + 4.);
    let boundary = cost_x(best);
    for (left, title, label, top, weighted) in [
        (
            117,
            "How likely is a lower cost?",
            "Probability density",
            0.24,
            false,
        ),
        (
            810,
            "How large is the expected gain?",
            "Gain × density",
            0.10,
            true,
        ),
    ] {
        let y = |value: f64| 345. * (1. - value / top);
        let color = if weighted { green } else { blue };
        let mut curve = String::new();
        let mut shaded = String::new();
        for i in 0..=900 {
            let c = f64::from(i) / 50. - 4.;
            let weight = if weighted { (best - c).max(0.) } else { 1. };
            write!(curve, "{:.1},{:.3} ", cost_x(c), y(weight * density(c))).unwrap();
            if c == best {
                shaded.clone_from(&curve);
            }
        }
        write!(
            svg,
            r##"<g transform="translate({left} 217)">
<text x="270" y="-35" font-size="26">{title}</text>
<text transform="translate(-79 172.5) rotate(-90)">{label}</text>
<text x="270" y="405">Modeled cost <tspan font-style="italic">c</tspan></text>
<polygon points="0,345 {shaded}{boundary},345" fill="#a6dfc3"/>
<path d="M0 345H540" stroke="{gray}" stroke-width="1.8"/>
<path d="M{boundary} 0V345" stroke="{green}" stroke-width="2.3" stroke-dasharray="8 6"/>
<text x="223" y="22" text-anchor="end" fill="{green}" font-size="20">Best so far = {best}</text>
<polyline points="{curve}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>
<g fill="{gray}" font-size="19">"##
        )
        .unwrap();
        for tick in (-4..=14).step_by(2) {
            let x = cost_x(f64::from(tick));
            let label = tick.to_string().replace('-', "−");
            write!(svg, r#"<text x="{x}" y="376">{label}</text>"#).unwrap();
        }
        for tick in 0..=5 {
            let value = f64::from(tick) * if weighted { 0.02 } else { 0.04 };
            write!(
                svg,
                r#"<text x="-14" y="{}" text-anchor="end">{value:.2}</text>"#,
                y(value) + 6.
            )
            .unwrap();
        }
        svg.push_str("</g>");
        if weighted {
            write!(svg, r#"<g fill="{green}" font-size="21">
<text x="91" y="105">Expected gain</text>
<text x="91" y="132" font-size="24">{expected:.3}</text>
<path d="M109 145L177 273M164 265L177 273L178 258" stroke="{green}" fill="none" stroke-width="2.2"/>
</g>
<g fill="{gray}" font-size="21">
<text x="392" y="218">Costs at or above {best}</text>
<text x="392" y="245">give zero gain.</text>
</g>
<text x="270" y="465">Multiply the density by the gain max(4 − <tspan font-style="italic">c</tspan>, 0).</text>
<text x="270" y="495">The shaded area gives the expected gain.</text>"#).unwrap();
        } else {
            let peak = y(density(6.));
            write!(
                svg,
                r#"<g fill="{blue}" font-size="20">
<path d="M300 {peak}V345" stroke="{blue}" stroke-width="2.2" stroke-dasharray="3 5"/>
<text x="300" y="40">Mean = 6</text>
<text x="454" y="78">Normal model</text>
<text x="454" y="104">Standard deviation 2</text>
<path d="M432 116L380 216" stroke="{blue}" stroke-width="2"/>
</g>
<g fill="{green}" font-size="21">
<text x="91" y="150">{chance:.1}% chance</text>
<text x="91" y="177">of a lower cost</text>
<path d="M125 190L222 305M207 300L222 305L218 290" stroke="{green}" fill="none" stroke-width="2.2"/>
</g>
<text x="270" y="465">The shaded area gives the chance of beating 4.</text>
<text x="270" y="495">A fixed cost of 6 could never beat 4.</text>"#
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(svg, r#"<text x="700" y="775" font-size="23">Designs <tspan font-style="italic">x</tspan> = 1 and <tspan font-style="italic">x</tspan> = 2 tie for the highest expected gain. The search tests <tspan font-style="italic">x</tspan> = 1 first and gains {best} − {observed} = {}.</text>
</g></svg>"#, best - observed).unwrap();
    SvgPlot {
        svg,
        plotted: 2,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
