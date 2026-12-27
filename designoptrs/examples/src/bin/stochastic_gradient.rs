//! Compare the loss during stochastic updates with the loss at the epoch endpoint.
//!
//! Fit one number x to six targets. Each target y contributes (x - y)² / 2.
//! The full loss averages these six terms. Its derivative is x minus the mean
//! target, so the minimum occurs at x = 4.
//!
//! Stochastic gradient descent (SGD) uses a subset of targets at each step.
//! Each epoch shuffles the targets into three pairs. The gradient for a pair
//! is x minus the pair mean. A learning rate of one moves x to that mean.
//! The solver measures each pair's loss before its update. Their average
//! combines losses at different values of x. With `record_full_objective=True`,
//! the solver also evaluates all six targets at the same x after each epoch.
//! This extra pass costs six objective rows per epoch.
//!
//! In the fifth epoch the mean batch loss rises. The last pair happens to
//! have mean 4, so the full loss reaches its minimum. The final full gradient
//! confirms stationarity. Another shuffle can move x away again.
//! See [`designopt_point::stochastic_gradient`] for the update rules.
//!
//! Compare the last two epochs in decision.svg. Which loss compares the two final designs?
//! Run `cargo run -p designopt-examples --bin stochastic_gradient` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::stochastic::StochasticProblem;
use designopt_point::stochastic_gradient::{
    StochasticGradientIteration, StochasticGradientOptions, stochastic_gradient,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

const TARGETS: [f64; 6] = [1., 2., 3., 5., 6., 7.];

fn full_loss(p: ndarray::ArrayView1<'_, f64>) -> f64 {
    TARGETS.iter().map(|y| (p[0] - y).powi(2) / 2.).sum::<f64>() / TARGETS.len() as f64
}

/// Check the final pair, both losses and the independent full-gradient test.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare the mean batch loss with the full loss at the end of each epoch.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    // The full-loss calls include all six targets. Only a pair produces an update.
    let mut last_pair = [0.0; 2];
    let mut loss = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        if let &[i, j] = indices {
            last_pair = [TARGETS[i], TARGETS[j]];
        }
        Ok(Array1::from_shape_fn(indices.len(), |j| {
            0.5 * (x[[j, 0]] - TARGETS[indices[j]]).powi(2)
        }))
    };
    let mut gradient = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        Ok(Array2::from_shape_fn(x.dim(), |(j, k)| {
            x[[j, k]] - TARGETS[indices[j]]
        }))
    };
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        TARGETS.len(),
        array![0.],
        None,
        Default::default(),
    )?;
    let options = StochasticGradientOptions {
        batch_size: 2,
        learning_rate: 1.0,
        max_iterations: 5,
        record_full_objective: true,
        ..Default::default()
    };
    // This shuffle illustrates opposite changes in the two measured losses.
    let mut rng = ChaCha8Rng::seed_from_u64(3667);
    let predicted = explain_steps(&out, &options, &rng)?;

    let result = stochastic_gradient(&mut problem, &mut rng, &options, None)?;
    let history = &result.history;
    say!(out, "Recorded first endpoint {}", history[0].point);
    let mean = TARGETS.iter().sum::<f64>() / TARGETS.len() as f64;
    let [a, b] = last_pair;
    if !(result.success
        && history.len() == 5
        && history[0].point[0] == predicted
        && result.point[0] == mean
        && (a + b) / 2.0 == mean
        && result.projected_gradient_norm == Some(0.0))
    {
        return Err(DesignOptError::Numerical(format!(
            "The fifth epoch did not reach the mean target. {}",
            result.message
        )));
    }

    say!(out, "Fit one number x to the targets {TARGETS:?}.");
    for epoch in history {
        let x = epoch.point[0];
        let full = epoch.objective_value.ok_or_else(|| {
            DesignOptError::Numerical("Missing full loss at an epoch endpoint.".into())
        })?;
        let expected = full_loss(epoch.point.view());
        if full != expected {
            return Err(DesignOptError::Numerical(
                "The full loss must use the same endpoint for every target.".into(),
            ));
        }
        say!(
            out,
            "Epoch {}   x = {x:.1}   mean batch loss = {:.3}   full loss = {full:.3}",
            epoch.iteration,
            epoch.mean_batch_loss
        );
    }
    let previous = &history[3];
    let last = &history[4];
    if !(last.mean_batch_loss > previous.mean_batch_loss
        && last.objective_value.expect("verified full loss")
            < previous.objective_value.expect("verified full loss"))
    {
        return Err(DesignOptError::Numerical(
            "The two losses must move in opposite directions in epoch 5.".into(),
        ));
    }
    let norm = result
        .projected_gradient_norm
        .expect("verified final gradient");
    say!(
        out,
        "The last pair gives x = ({a} + {b}) / 2 = {mean}. The full gradient has norm {norm}."
    );
    say!(
        out,
        "The run used {} loss rows and {} gradient rows.",
        result.counts.objective,
        result.counts.gradient
    );
    out.write_svg("decision.svg", &loss_figure(history, last_pair, norm))?;
    say!(
        out,
        "{} after {} epochs.",
        result.status.as_str(),
        result.n_iterations
    );
    let path = recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result.history.iter().map(|s| {
            (
                s.iteration,
                s.point.view(),
                s.objective_value.expect("full objective retained"),
            )
        }),
    );
    show_path(
        &out,
        "Stochastic gradient descent",
        &path,
        &PointBounds::unbounded(1)?,
        full_loss,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &StochasticGradientOptions,
    rng: &ChaCha8Rng,
) -> Result<f64> {
    // Replay the first epoch with a copy of the seeded generator.
    let mut pairs = TARGETS;
    pairs.shuffle(&mut rng.clone());
    let mut predicted = 0.;
    for pair in pairs.chunks_exact(options.batch_size) {
        let slope = predicted - (pair[0] + pair[1]) / 2.;
        predicted -= options.learning_rate * slope;
        say!(
            out,
            "Pair {pair:?}   gradient {slope}   predicted x {predicted}"
        );
    }
    Ok(predicted)
}

/// Compare measured losses on one vertical scale. The labels align with the final observations.
fn loss_figure(history: &[StochasticGradientIteration], [a, b]: [f64; 2], norm: f64) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let full_text = hex(darker_color(item_color(0), 0.8));
    let batch_text = hex(darker_color(item_color(3), 0.8));
    let ink = "#142f46";
    let detail = "#354861";
    let title = "In epoch 5, mean batch loss rises while full loss falls";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500" viewBox="0 0 900 500">
<title>{title}</title>
<desc>The last pair moves x to the mean of the six targets. This minimizes the full loss even though the pairs incurred a higher mean loss during the updates.</desc>
<rect width="900" height="500" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="17">
<text x="450" y="30" font-size="24">{title}</text>
<text x="450" y="59" font-size="18" fill="{detail}">Each target y gives loss (x <tspan stroke="{detail}" stroke-width="0.65">−</tspan> y)<tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> / 2. With learning rate 1, each update sets x to a pair’s mean.</tspan></text>
<text transform="translate(24 256) rotate(-90)" font-size="19">Mean loss</text>
<text x="336" y="482" font-size="19">Epoch</text>"##
    );
    let y = |loss: f64| 422.0 - 83.0 * (loss - 2.0);
    for tick in 2..=6 {
        let row = y(f64::from(tick));
        write!(
            svg,
            r##"<path d="M66 {row}H600" stroke="#d7e0e9" stroke-width="1.2"/>
<text x="54" y="{}">{tick}</text>"##,
            row + 5.5
        )
        .unwrap();
    }
    let mut batch = String::new();
    let mut full = String::new();
    let mut markers = String::new();
    for epoch in history {
        let x = 82 + 127 * (epoch.iteration - 1);
        let pair_y = y(epoch.mean_batch_loss);
        let full_y = y(epoch.objective_value.expect("verified full loss"));
        write!(batch, "{x},{pair_y} ").unwrap();
        write!(full, "{x},{full_y} ").unwrap();
        write!(
            markers,
            r#"<text x="{x}" y="451">{}</text>
<rect x="{}" y="{}" width="11" height="11" stroke="{purple}" stroke-width="2.8" fill="white"/>
<circle cx="{x}" cy="{full_y}" r="7.5" fill="{blue}" stroke="white" stroke-width="1.8"/>"#,
            epoch.iteration,
            x as f64 - 5.5,
            pair_y - 5.5
        )
        .unwrap();
    }
    let last = &history[4];
    let x = last.point[0];
    let mean_batch_loss = last.mean_batch_loss;
    let full_loss = last.objective_value.expect("verified full loss");
    let targets = TARGETS.map(|y| y.to_string()).join(", ");
    write!(svg, r#"<g fill="none" stroke-width="3.5" stroke-linejoin="round">
<polyline points="{batch}" stroke="{purple}" stroke-dasharray="10 6"/>
<polyline points="{full}" stroke="{blue}"/></g>
{markers}
<g text-anchor="start" fill="{detail}">
<g transform="translate(620 {})">
<text y="6" fill="{batch_text}" font-size="20">Mean batch loss  {mean_batch_loss:.3}</text>
<text y="32">Each pair’s loss before its update</text>
</g>
<g transform="translate(620 224)" fill="{ink}" font-size="18">
<text y="-20">Targets  {targets} (mean {x})</text>
<text y="11">Last pair</text>
<text y="38" font-size="20">x <tspan stroke="{ink}" stroke-width="0.65">=</tspan> ({a} <tspan stroke="{ink}" stroke-width="0.65">+</tspan> {b}) / 2 <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {x}</text>
<text y="78">The mean minimizes full loss.</text>
<text y="106">Full gradient norm <tspan stroke="{ink}" stroke-width="0.65">=</tspan> {norm}</text>
</g>
<g transform="translate(620 {})">
<text y="6" fill="{full_text}" font-size="20">Full loss  {full_loss:.3}</text>
<text y="32">All six targets at the epoch’s end</text>
</g></g></g></svg>"#, y(mean_batch_loss), y(full_loss)).unwrap();
    SvgPlot {
        svg,
        plotted: 2 * history.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
