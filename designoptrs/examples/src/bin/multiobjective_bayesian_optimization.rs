//! Compare the expected and measured gains from one new observation.
//!
//! From `designoptrs`, run
//! `cargo run -p designopt-examples --bin multiobjective_bayesian_optimization`.
//! A plain run saves the console output and figure below `RESULTS` and opens
//! the figure index. Use `--no-show` to keep it closed. Use `--no-save` to
//! check the calculation without writing files. Use `--help` for all options.
//!
//! An integer design x from 0 to 9 has two costs, `1 + x` and `10 - x^2 / 9`.
//! Increasing x improves the second cost and worsens the first. The solver
//! observes designs 0, 3 and 9 first. The budget allows one more observation.
//!
//! Each measured pair covers a rectangle up and right to the reference
//! point (11, 11). The area of the union is the hypervolume. The archive
//! holds the pairs that no observation improves in one cost without worsening
//! the other. Only previously uncovered area contributes to the gain.
//!
//! The solver fits an independent Gaussian process to each cost. Expected
//! hypervolume improvement (EHVI) averages the gain over the predicted cost
//! distributions. The solver integrates this average exactly for each of the
//! seven trials. It measures only the design with the highest expected gain.
//! Its actual costs determine the added area.
//! See [`designopt_point::multiobjective_bayesian_optimization`] for the method.
//!
//! To inspect the prediction, call `model.predict(step.offspring.view(), UncertaintyKind::Latent)`
//! on each model in `step.surrogates`. Compare the means with `step.offspring_objectives`.

//!
//! The full run explores all ten integer designs. At the reference (11, 11)
//! each design x covers a unit strip of height 1 + x²/9. Check their sum.
//! Try four new observations instead of seven. Which strips remain incomplete?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::OptimizationStatus;
use designopt_point::hypervolume::pareto_hypervolume;
use designopt_point::multiobjective_bayesian_optimization::{
    MultiobjectiveBayesianAcquisition, MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions, multiobjective_bayesian_optimization,
};
use designopt_point::population::ParetoProblem;
use ndarray::{Array1, ArrayView1, Axis, Slice, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Compare the selected trial with the measured change in archive area.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare expected and measured gains in hypervolume.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![0.0], array![9.0])?;
    let mut costs = |point: ArrayView1<'_, f64>| {
        let x = point[0];
        Ok(array![1.0 + x, 10.0 - x.powi(2) / 9.0])
    };
    let mut problem = ParetoProblem::new(&mut costs, &bounds);
    problem.integer_variables = vec![0];
    let options = MultiobjectiveBayesianOptions {
        acquisition: MultiobjectiveBayesianAcquisition::Ehvi,
        initial_evaluations: 3,
        trial_batch_size: 64,
        max_iterations: 1,
        hypervolume_reference_point: Some(array![11.0, 11.0]),
        ..Default::default()
    };
    let result = multiobjective_bayesian_optimization(
        &mut problem,
        Some(array![[0.0], [3.0], [9.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )?;
    explain_steps(&out, &result)?;

    let full = multiobjective_bayesian_optimization(
        &mut problem,
        Some(array![[0.], [3.], [9.]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &MultiobjectiveBayesianOptions {
            max_iterations: 7,
            ..options
        },
        None,
    )?;
    let exact: f64 = (0..=9).map(|x| 1. + f64::from(x * x) / 9.).sum();
    let area = full
        .final_hypervolume
        .ok_or_else(|| DesignOptError::Numerical("Expected a checked hypervolume.".into()))?;
    say!(
        out,
        "Full search {}   {} objective rows   {} model fits   {} scored candidates",
        full.status.as_str(),
        full.counts.objective,
        full.model_fits,
        full.acquisition_rows
    );
    say!(out, "Observed area {area:.6}   complete area {exact:.6}");
    if area > exact + 1e-10 || full.pareto_designs.nrows() != full.counts.objective {
        return Err(DesignOptError::Numerical(
            "Expected one tradeoff per measured design.".into(),
        ));
    }

    if out.folder().is_some() {
        let side = designopt_examples::PANEL_SIZE[0] / 2;
        let front = designopt_plotting::pareto_archive_svg(
            &designopt_plotting::ParetoArchiveData {
                pareto_designs: full.pareto_designs.view(),
                pareto_objectives: full.pareto_objectives.view(),
                final_population_objectives: Some(full.final_population_objectives.view()),
                lower_bounds: &[0.],
                upper_bounds: &[9.],
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: side,
                height: side,
                ..Default::default()
            },
        )?;
        out.write_svg("front.svg", &front)?;
    }

    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::multiobjective_bayesian_optimization::MultiobjectiveBayesianResult,
) -> Result<()> {
    let ([step], Some(reference), Some(area)) = (
        result.history.as_slice(),
        &result.hypervolume_reference_point,
        result.final_hypervolume,
    ) else {
        return Err(DesignOptError::Numerical(
            "Expected one observation and a checked archive volume.".into(),
        ));
    };

    let old = step
        .population_objectives
        .slice_axis(Axis(0), Slice::from(..step.training_sample_count));
    let initial_area = pareto_hypervolume(old, reference.view())?
        .ok_or_else(|| DesignOptError::Numerical("The initial area is unavailable.".into()))?;
    let mut trials: Vec<_> = step
        .trial_points
        .column(0)
        .iter()
        .copied()
        .zip(step.predicted_improvement.iter().copied())
        .collect();
    trials.sort_by(|a, b| a.0.total_cmp(&b.0));
    let chosen = step.offspring[[0, 0]];
    let pair = step.offspring_objectives.row(0);
    if !(result.status == OptimizationStatus::MaxIterations
        && !result.success
        && result.counts.objective == 4
        && trials.iter().map(|t| t.0).eq([1., 2., 4., 5., 6., 7., 8.])
        && trials
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|t| t.0)
            == Some(chosen)
        && chosen == 6.0
        && pair == array![7.0, 6.0]
        && initial_area == 25.0
        && step.hypervolume == Some(area)
        && area == 34.0)
    {
        return Err(DesignOptError::Numerical(format!(
            "Expected design 6 to add nine square units after three initial observations. Selected {chosen} from {trials:?}."
        )));
    }

    say!(
        out,
        "The initial archive covers {initial_area} square units."
    );
    for (design, gain) in &trials {
        say!(out, "Design {design} has expected gain {gain:.2}.");
    }
    say!(
        out,
        "The solver measures design {chosen}. Its costs are {} and {}.",
        pair[0],
        pair[1]
    );
    say!(out, "The archive now covers {area} square units.");
    say!(
        out,
        "The solver stopped with {} after one new measurement.",
        result.status.as_str()
    );
    if out.folder().is_some() {
        out.write_svg(
            "multiobjective_bayesian_optimization.svg",
            &gain_svg(step, reference, initial_area, area),
        )?;
    }

    // The old designs 3 and 9 bound the additional rectangle above and to the right.
    let gain = (10. - pair[0]) * (9. - pair[1]);
    if (initial_area + gain - area).abs() > 1e-10 {
        return Err(DesignOptError::Numerical(
            "Check the measured area gain.".into(),
        ));
    }
    Ok(())
}

/// Show the same selected design in the trial ranking and in the cost plane.
fn gain_svg(
    step: &MultiobjectiveBayesianIteration,
    reference: &Array1<f64>,
    initial_area: f64,
    area: f64,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465971";
    let blue = "#135d90";
    let purple = "#8a2b77";
    let chosen = step.offspring[[0, 0]];
    let expected = step
        .predicted_improvement
        .iter()
        .copied()
        .fold(0.0, f64::max);
    let title = "How expected hypervolume improvement selects the next design";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="850" viewBox="0 0 1280 850">
<title>{title}</title>
<desc>Design {chosen} has the largest expected gain, {expected:.2}. The measured costs expand the covered area from {initial_area} to {area}.</desc>
<rect width="1280" height="850" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="640" y="51" font-size="34">{title}</text>
<g fill="{gray}" font-size="22">
<text x="640" y="97">Choose an integer <tspan font-style="italic">x</tspan> from 0 to 9 to minimize 1 + <tspan font-style="italic">x</tspan> and 10 − <tspan font-style="italic">x</tspan><tspan dy="-8" font-size="16">2</tspan><tspan dy="8">/9. We know the costs at </tspan><tspan font-style="italic">x</tspan> = 0, 3, 9.</text>
<text x="640" y="129">Hypervolume is the shaded area between the measured cost pairs and the fixed reference point.</text>
</g>
<g font-size="26">
<text x="368" y="185">1. Predict the gain for each trial</text>
<text x="992" y="185">2. Measure the costs at <tspan font-style="italic">x</tspan> = {chosen}</text>
</g>
<g transform="translate(112 634)">
<text x="256" y="63">Trial design <tspan font-style="italic">x</tspan></text>
<text transform="translate(-69 -210) rotate(-90)">Expected gain in area</text>"##
    );

    // One slot per integer keeps the previously measured design visible.
    let top = 14.0_f64.max((expected / 2.0).ceil() * 2.0);
    let scale = 420.0 / top;
    for tick in (0..=top as usize).step_by(2) {
        let y = -(tick as f64) * scale;
        let line = if tick == 0 { "#899eaf" } else { "#dce4ec" };
        write!(
            svg,
            r##"<path d="M0 {y}h512" stroke="{line}" stroke-width="1.5"/>
<text x="-16" y="{}" text-anchor="end" fill="{gray}" font-size="19">{tick}</text>"##,
            y + 6.0
        )
        .unwrap();
    }
    let position = |x: f64| 64.0 * (x - 0.5);
    for tick in 1..=8 {
        write!(
            svg,
            r#"<text x="{}" y="29" fill="{gray}" font-size="19">{tick}</text>"#,
            position(f64::from(tick))
        )
        .unwrap();
    }
    write!(
        svg,
        r#"<g transform="translate({} -107) rotate(-90)">
<rect x="-90" y="-16" width="180" height="30" fill="white"/>
<text y="6" fill="{gray}" font-size="20">Already measured</text></g>"#,
        position(3.0)
    )
    .unwrap();
    for (&design, &score) in step
        .trial_points
        .column(0)
        .iter()
        .zip(&step.predicted_improvement)
    {
        let x = position(design);
        let height = score * scale;
        let color = if design == chosen { purple } else { blue };
        write!(
            svg,
            r#"<g transform="translate({x} -{height})" fill="{color}">
<rect x="-22" width="44" height="{height}"/>
<rect x="-27" y="-27" width="54" height="25" fill="white"/>
<text y="-9" font-size="20">{score:.2}</text></g>"#
        )
        .unwrap();
    }
    write!(
        svg,
        r#"</g>
<g transform="translate(782 634)">
<text x="210" y="63">First cost</text>
<text transform="translate(-69 -210) rotate(-90)">Second cost</text>"#
    )
    .unwrap();
    for tick in (0..=12).step_by(2) {
        let pos = 35 * tick;
        write!(
            svg,
            r##"<path d="M{pos} 0v-420 M0 -{pos}h420" stroke="#e0e7ee" stroke-width="1.3"/>
<g fill="{gray}" font-size="19">
<text x="{pos}" y="29">{tick}</text>
<text x="-16" y="{}" text-anchor="end">{tick}</text></g>"##,
            6 - pos
        )
        .unwrap();
    }

    let old = step
        .population_objectives
        .slice_axis(Axis(0), Slice::from(..step.training_sample_count));
    let (rx, ry) = (35.0 * reference[0], -35.0 * reference[1]);
    // The three initial pairs are already ordered by increasing first cost.
    let mut edge = String::new();
    for (i, pair) in old.rows().into_iter().enumerate() {
        let (x, y) = (35.0 * pair[0], -35.0 * pair[1]);
        write!(
            svg,
            r##"<rect x="{x}" y="{ry}" width="{}" height="{}" fill="#cfe5f4"/>"##,
            rx - x,
            y - ry
        )
        .unwrap();
        if i == 0 {
            write!(edge, "M{x} {y}").unwrap();
        } else {
            write!(edge, "H{x}V{y}").unwrap();
        }
    }
    write!(
        svg,
        r#"<path d="{edge}" fill="none" stroke="{blue}" stroke-width="2.5"/>
<text x="246" y="-343" fill="{blue}">Initial area {initial_area}</text>
<g transform="translate({rx} {ry})">
<path d="M0 -11L11 0L0 11L-11 0Z" fill="{ink}" stroke="white" stroke-width="2"/>
<rect x="-196" y="-31" width="181" height="25" fill="white"/>
<text x="-19" y="-12" text-anchor="end">Reference ({}, {})</text></g>"#,
        reference[0], reference[1]
    )
    .unwrap();
    for (i, pair) in old.rows().into_iter().enumerate() {
        let design = step.population[[i, 0]];
        let (x, y) = (35.0 * pair[0], -35.0 * pair[1]);
        let (dx, dy) = if design == 9.0 { (-51, 6) } else { (0, 35) };
        write!(
            svg,
            r#"<g transform="translate({x} {y})" fill="{blue}">
<circle r="9" stroke="white" stroke-width="2.5"/>
<g transform="translate({dx} {dy})">
<rect x="-29" y="-19" width="58" height="24" fill="white"/>
<text><tspan font-style="italic">x</tspan> = {design}</text></g></g>"#
        )
        .unwrap();
    }

    // Only the gap to the next first cost and the preceding second cost is new.
    let pair = step.offspring_objectives.row(0);
    let (x, y) = (pair[0], pair[1]);
    let width = old[[2, 0]] - x;
    let height = old[[1, 1]] - y;
    let gain = area - initial_area;
    write!(svg, r##"<g transform="translate({} {})" fill="{purple}">
<rect y="-{}" width="{}" height="{}" fill="#f4d9e8" stroke="{purple}" stroke-width="2.5"/>
<text x="{}" y="{}" font-size="20">{width} × {height} = {gain}</text>
<path d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="2"/>
<rect x="-134" y="-15" width="115" height="30" fill="white"/>
<text x="-22" y="7" text-anchor="end"><tspan font-style="italic">x</tspan> = {chosen}  ({x}, {y})</text></g></g>
<text x="368" y="739" font-size="22">A model predicts possible cost pairs for each trial.</text>
<text x="992" y="739" font-size="22">The measured pair adds a square of side {width}.</text>
<text x="368" y="770" font-size="22">Expected gain averages the gains for these pairs.</text>
<text x="992" y="770" font-size="22" fill="{purple}">The shaded area grows from {initial_area} to {area}.</text>
<text x="640" y="822" font-size="22">The highest expected gain is {expected:.2} at <tspan font-style="italic">x</tspan> = {chosen}. The measured gain is {gain}.</text>
</g></svg>"##, 35.0 * x, -35.0 * y, 35.0 * height, 35.0 * width, 35.0 * height, 17.5 * width, 7.0 - 17.5 * height).unwrap();
    SvgPlot {
        svg,
        plotted: step.trial_points.nrows() + step.population.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
