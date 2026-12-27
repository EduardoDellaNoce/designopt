//! See why a radial basis search can pass over the lowest predicted merit.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin radial_basis_optimization`.
//! A plain run saves `Console Output.txt` and `radial_basis_optimization.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! The search minimizes `f(x) = (2x - 1.25)^2` on the unit interval. Observations
//! at 0, 0.5 and 1 leave the budget for one more evaluation. Four candidates
//! compete for it. The example replays the draws from the saved random state
//! and checks the winner against the recorded trial.
//!
//! The cubic radial basis model adds a line to a weighted sum of cubed distances.
//! The weights sum to zero and their first moment vanishes. Equal sample spacing
//! therefore gives weights proportional to (1, -2, 1). The second difference of
//! the three merits is 2. The same difference of the weighted distance sum with
//! coefficients (1, -2, 1) is 1. The factor is therefore 2. Matching the endpoints
//! gives the line `1/16 - x`.
//!
//! The search scales predicted merit and distance to the nearest sample separately.
//! Among the four candidates, linear scaling assigns cost 0 to the best value
//! and 1 to the worst. Lower predictions and longer distances reduce cost.
//! The trial minimizes the weighted sum of the two costs.
//! See [`designopt_point::radial_basis_optimization`] for the method.

//!
//! The full search minimizes (2x - 1.25)² on [0, 1]. Its minimum is zero at 0.625.
//! Only selected trials add observations. The dashboard follows the best measured cost.
//! Try four candidates again. Which trial first improves the initial best?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::TAU;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BLUE, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::radial_basis_optimization::{
    RadialBasisIteration, RadialBasisOptions, radial_basis_optimization,
};
use designopt_point::sequential_model::SequentialModelResult;
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use rand::Rng;

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one radial basis search decision.")?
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
    let controls = RadialBasisOptions {
        initial_evaluations: 3,
        candidate_count: 64,
        seed: 18,
        max_evaluations: 18,
        ..Default::default()
    };
    let full = radial_basis_optimization(&mut search, &controls, None)?;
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
        "Radial basis search",
        &full.trajectory(),
        &domain,
        bowl,
        &[],
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((2. * x[0] - 1.25).powi(2));
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let starts = array![[0.], [0.5], [1.]];
    let mut problem = PointProblem::new(&mut objective, bounds, starts.row(0));
    problem.initial_design = starts;
    let options = RadialBasisOptions {
        initial_evaluations: 3,
        candidate_count: 4,
        max_evaluations: 4,
        seed: 333,
        ..Default::default()
    };
    let result = radial_basis_optimization(&mut problem, &options, None)?;
    if result.status != OptimizationStatus::MaxEvaluations
        || result.counts.objective != 4
        || result.acquisition_rows != 4
        || result.history.len() != 1
    {
        return Err(DesignOptError::Numerical(
            "The four evaluations must include exactly one trial from four candidates.".into(),
        ));
    }
    let trial = &result.history[0];
    let rows = replay(&result, options.perturbation_scale)?;
    say!(
        out,
        "The score gives {:.0}% to prediction and {:.0}% to distance.",
        100. * trial.prediction_weight,
        100. * (1. - trial.prediction_weight)
    );
    for (letter, row) in "ABCD".chars().zip(&rows) {
        say!(
            out,
            "{letter} at x = {:.6} has prediction {:.6}, distance {:.6} and score {:.4} + {:.4} ≈ {:.4}.",
            row.x,
            row.prediction,
            row.distance,
            row.merit_cost,
            row.distance_cost,
            row.score()
        );
    }
    say!(
        out,
        "D wins. Its observed merit is {:.4}.",
        trial.trial_value
    );
    say!(
        out,
        "The budget ended after {} evaluations.",
        result.counts.objective
    );
    if out.folder().is_some() {
        out.write_svg(
            "radial_basis_optimization.svg",
            &decision_svg(&result, &rows),
        )?;
    }
    Ok(())
}

/// Evaluate the cubic interpolant through the initial samples on the unit interval.
fn prediction(x: f64) -> f64 {
    let radial = 2. * (x.powi(3) - 2. * (x - 0.5).abs().powi(3) + (1. - x).powi(3));
    radial + 1. / 16. - x
}

struct Candidate {
    x: f64,
    prediction: f64,
    distance: f64,
    merit_cost: f64,
    distance_cost: f64,
}

impl Candidate {
    fn score(&self) -> f64 {
        self.merit_cost + self.distance_cost
    }
}

/// Replay the candidate pool and check the ranking against the observed trial.
fn replay(
    result: &SequentialModelResult<RadialBasisIteration>,
    scale: f64,
) -> Result<[Candidate; 4]> {
    let trial = &result.history[0];
    let samples = [0, 1, 2].map(|i| result.observed_points[(i, 0)]);
    let merits = [0, 1, 2].map(|i| result.observed_values[i]);
    if samples.map(prediction) != merits || merits[1] >= merits[0].min(merits[2]) {
        return Err(DesignOptError::Numerical(
            "The curve must interpolate the samples with the best observation at the center."
                .into(),
        ));
    }
    // Supplied starts consume no draws. Two uniform samples come first.
    // Each local step uses a Box-Muller draw from the same random stream.
    let mut rng = result.initial_rng_state.clone();
    let uniform = [rng.random::<f64>(), rng.random::<f64>()];
    let mut local = || {
        let radius = (-2. * (-rng.random::<f64>()).ln_1p()).sqrt();
        let gaussian = radius * (TAU * rng.random::<f64>()).cos();
        (samples[1] + scale * gaussian).clamp(0., 1.)
    };
    let mut x = [uniform[0], uniform[1], local(), local()];
    x.sort_by(f64::total_cmp);
    let predicted = x.map(prediction);
    let distance = x.map(|p| {
        samples
            .map(|s| (p - s).abs())
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    });
    let low = predicted.into_iter().fold(f64::INFINITY, f64::min);
    let high = predicted.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let near = distance.into_iter().fold(f64::INFINITY, f64::min);
    let far = distance.into_iter().fold(0., f64::max);
    let weight = trial.prediction_weight;
    let rows = [0, 1, 2, 3].map(|i| Candidate {
        x: x[i],
        prediction: predicted[i],
        distance: distance[i],
        merit_cost: weight * (predicted[i] - low) / (high - low),
        distance_cost: (1. - weight) * (far - distance[i]) / (far - near),
    });
    if !(low == predicted[2]
        && far == distance[0]
        && distance[3] == (x[3] - samples[1]).abs()
        && rows[..3]
            .iter()
            .all(|other| rows[3].score() < other.score())
        && trial.trial_point[0] == x[3]
        && trial.trial_value < merits[1])
    {
        return Err(DesignOptError::Numerical(
            "The combined score must select D and improve the best merit.".into(),
        ));
    }
    Ok(rows)
}

/// Connect each model prediction to the two contributions to its score.
fn decision_svg(
    result: &SequentialModelResult<RadialBasisIteration>,
    rows: &[Candidate; 4],
) -> SvgPlot {
    let trial = &result.history[0];
    let d = &rows[3];
    let ink = "#12283d";
    let gray = "#42566e";
    let gold = "#956300";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(BLUE);
    let green = hex(darker_color(GOOD_COLOR, 0.75));
    let title = "Why does radial basis search choose D?";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="760" viewBox="0 0 1340 760">
<title>{title}</title>
<desc>C has the lowest prediction and A is farthest from its nearest sample. D balances both costs and earns the final evaluation.</desc>
<defs><pattern id="distance" patternUnits="userSpaceOnUse" width="9" height="9">
<rect width="9" height="9" fill="{gold}"/>
<path d="M-1 1L1 -1M-1 10L10 -1M8 10L10 8" stroke="white" stroke-width="1.4"/>
</pattern></defs>
<rect width="1340" height="760" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="670" y="52" font-size="34">{title}</text>
<text x="670" y="101" font-size="23" fill="{gray}">Minimize the merit <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>) = (2<tspan font-style="italic">x</tspan> − 1.25)<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> on [0, 1].</tspan><tspan dx="22">The samples used 3 of 4 evaluations.</tspan></text>
<g font-size="24">
<text x="340" y="162">C has the lowest prediction of the four candidates</text>
<text x="980" y="162">The lowest combined score wins</text>
</g>
<text transform="translate(32 352) rotate(-90)">Merit (lower is better)</text>
<text x="350" y="568">Design <tspan font-style="italic">x</tspan></text>
<g fill="{gray}" font-size="20">"##
    );
    let px = |x: f64| 110. + 480. * x;
    let py = |f: f64| 495. - 177. * f;
    for tick in [0., 0.5, 1., 1.5] {
        let y = py(tick);
        write!(
            svg,
            r##"<path d="M96 {y}H604" stroke="#e1e9f0" stroke-width="1.5"/>
<text x="82" y="{}" text-anchor="end">{tick:.1}</text>"##,
            y + 7.
        )
        .unwrap();
    }
    for tick in [0., 0.25, 0.5, 0.75, 1.] {
        write!(svg, r#"<text x="{}" y="534">{tick:.2}</text>"#, px(tick)).unwrap();
    }
    write!(
        svg,
        r#"<text x="739" y="213" font-style="italic">x</text>
<text x="841" y="213">Prediction</text>
<text x="948" y="213">Distance</text>
<text x="1147" y="213">Score</text></g>
<polyline fill="none" stroke="{blue}" stroke-width="3.6" points=""#
    )
    .unwrap();
    for i in 0..=300 {
        let x = f64::from(i) / 300.;
        write!(svg, "{:.2},{:.2} ", px(x), py(prediction(x))).unwrap();
    }
    let nearest = px(result.observed_points[(1, 0)]);
    let winner = px(d.x);
    write!(svg, r##""/>
<path d="M{nearest} {}V249M{winner} 249V267" stroke="{gold}" stroke-width="2" stroke-dasharray="3 5" fill="none"/>
<path d="M{nearest} 249H{winner}M{nearest} 249l10 -5m-10 5l10 5M{winner} 249l-10 -5m10 5l-10 5" stroke="{gold}" stroke-width="2.6" fill="none"/>
<text x="{}" y="217" fill="{gold}">Distance {:.4}</text>
<rect x="653" y="437" width="656" height="56" fill="#e1f1eb"/>"##,
        py(result.observed_values[1]), (nearest + winner)/2., d.distance).unwrap();
    for i in 0..3 {
        write!(
            svg,
            r#"<circle cx="{}" cy="{}" r="9" stroke="white" stroke-width="2"/>"#,
            px(result.observed_points[(i, 0)]),
            py(result.observed_values[i])
        )
        .unwrap();
    }
    for (i, (letter, row)) in "ABCD".chars().zip(rows).enumerate() {
        let color = if i == 3 { green.as_str() } else { ink };
        let x = px(row.x);
        let y = py(row.prediction);
        let center = 264 + 67 * i;
        let merit = row.merit_cost * 300.;
        let distance = row.distance_cost * 300.;
        write!(
            svg,
            r#"<g fill="{color}">
<path d="M{x} 302V{y}" stroke="{color}" stroke-width="1.8" stroke-dasharray="7 5"/>
<path transform="translate({x} {y})" d="M0 -11L11 0L0 11L-11 0Z" stroke="white" stroke-width="2"/>
<text x="{x}" y="291" font-weight="bold">{letter}</text>
<g transform="translate(0 {center})">
<text x="678" y="7" font-weight="bold">{letter}</text>
<text x="739" y="7">{:.4}</text>
<text x="841" y="7">{:.4}</text>
<text x="948" y="7">{:.4}</text>
<g transform="translate(1010 0)">
<text x="{}" y="7" text-anchor="start">{:.3}</text>"#,
            row.x,
            row.prediction,
            row.distance,
            merit + distance + 10.,
            row.score()
        )
        .unwrap();
        if merit > 0. {
            write!(
                svg,
                r#"<rect y="-13" width="{merit}" height="26" fill="{blue}"/>"#
            )
            .unwrap();
        }
        if distance > 0. {
            write!(svg, r#"<rect x="{merit}" y="-13" width="{distance}" height="26" fill="url(#distance)"/>"#).unwrap();
        }
        if merit > 0. && distance > 0. {
            write!(
                svg,
                r#"<path d="M{merit} -13V13" stroke="white" stroke-width="2"/>"#
            )
            .unwrap();
        }
        svg.push_str("</g></g></g>");
    }
    write!(svg, r#"<g text-anchor="start">
<rect x="718" y="533" width="28" height="22" fill="{blue}"/>
<text x="758" y="551">{:.0}% prediction cost</text>
<rect x="1018" y="533" width="28" height="22" fill="url(#distance)"/>
<text x="1058" y="551">{:.0}% distance cost</text>
</g>
<g font-size="20">
<text x="340" y="617">Circles show samples. The curve shows the model.</text>
<text x="340" y="645">Diamonds mark the four predictions.</text>
<text x="340" y="673">Distance is the gap to the nearest sample.</text>
<text x="980" y="617">Lower predictions and longer distances reduce cost.</text>
<text x="980" y="645">Each cost scales linearly from best (0) to worst (1) among the four.</text>
<text x="980" y="673">D scores {:.3} + {:.3} = {:.3} after weighting.</text>
</g>
<text x="670" y="730" font-size="23">Evaluating D improves the best merit from {:.4} to {:.4}.</text>
</g></svg>"#,
        100. * trial.prediction_weight, 100. * (1. - trial.prediction_weight),
        d.merit_cost, d.distance_cost, d.score(), result.observed_values[1], trial.trial_value).unwrap();
    SvgPlot {
        svg,
        plotted: 3 + rows.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
