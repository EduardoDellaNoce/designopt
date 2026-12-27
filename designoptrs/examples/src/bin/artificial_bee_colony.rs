//! See how a scout replaces a stalled food source in an artificial bee colony.
//!
//! Five food sources hold designs for minimizing `f(x, y) = x² + y²`.
//! An employed bee tries to improve each source by changing one coordinate.
//! Five onlookers then choose sources independently. The probability of choosing
//! a source is proportional to its fitness, `1 / (1 + f)` for this objective.
//!
//! The table shows the sources after the employed bees finish. The map shows
//! four rejected neighbors of A. One came from its employed bee and three from
//! onlookers. A scout draws a new design uniformly in the box. The run keeps
//! the best observation separately. See [`designopt_point::population::artificial_bee_colony()`].
//!
//! Does a later scout replace the best source again? Inspect the recorded cycles.
//! Run `cargo run -p designopt-examples --bin artificial_bee_colony` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::population::{
    ArtificialBeeColonyIteration, ArtificialBeeColonyOptions, PopulationDetails, PopulationProblem,
    artificial_bee_colony,
};
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Inspect the first cycle and check how the best observation survives a scout replacement.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Trace onlooker choices and a scout replacement in an artificial bee colony.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-3., -3.], array![3., 3.])?;
    let starts = array![
        [0.25, -0.25],
        [-0.9, 0.95],
        [1.65, 0.9],
        [-1.75, -1.7],
        [1.7, -2.4]
    ];
    let mut options = ArtificialBeeColonyOptions {
        limit: Some(4),
        ..Default::default()
    };
    options.population.population_size = starts.nrows();
    options.population.max_iterations = 24;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let result = artificial_bee_colony(
        &mut PopulationProblem::new(&mut objective, &bounds),
        Some(starts.view()),
        &mut ChaCha8Rng::seed_from_u64(3282),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    explain_steps(&out, &result)?;

    show_domain(
        &out,
        "Artificial bee colony",
        &result,
        |x| x.dot(&x),
        0.,
        None,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::population::FeasiblePopulationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing first cycle.".into()))?;
    let (
        Some(PopulationDetails::ArtificialBeeColony(cycle)),
        Some(population),
        Some(best),
        Some(value),
    ) = (
        first.details.as_ref(),
        &first.population,
        first.best_feasible.as_ref().map(|row| &row.point),
        first
            .best_feasible
            .as_ref()
            .and_then(|row| row.objective_value),
    )
    else {
        return Err(DesignOptError::Numerical(
            "Expected a complete colony cycle.".into(),
        ));
    };

    // The onlookers draw from the sources after the employed bees finish.
    let mut sources = cycle.starting_population.clone();
    for (i, &accepted) in cycle.employed_accepted.iter().enumerate() {
        if accepted {
            sources.row_mut(i).assign(&cycle.employed_trials.row(i));
        }
    }
    let weights = sources.map_axis(ndarray::Axis(1), |p| 1.0 / (1.0 + p.dot(&p)));
    let total = weights.sum();
    let mut visits = [0; 5];
    let mut rejected = vec![cycle.employed_trials.row(0)];
    for (draw, &source) in cycle.onlooker_sources.iter().enumerate() {
        visits[source] += 1;
        if source == 0 && !cycle.onlooker_accepted[draw] {
            rejected.push(cycle.onlooker_trials.row(draw));
        }
    }
    if !(weights
        .iter()
        .zip(&cycle.onlooker_probabilities)
        .all(|(&w, &p)| (w / total - p).abs() < 1e-12)
        && visits[0] == 3
        && !cycle.employed_accepted[0]
        && rejected.len() == 4
        && rejected.iter().all(|trial| trial.dot(trial) > value)
        && cycle.scout_source == Some(0)
        && cycle.failures[0] == 0
        && best.view() == sources.row(0)
        && population
            .iter()
            .all(|source| source.point.dot(&source.point) > value))
    {
        return Err(DesignOptError::Numerical(
            "Expected the scout to replace A after four failed visits.".into(),
        ));
    }
    let new = population[0].point.view();
    say!(
        out,
        "A has probability {:.1}% per draw. {} onlookers choose it.",
        100.0 * cycle.onlooker_probabilities[0],
        visits[0]
    );
    say!(
        out,
        "After {} failed trials the scout replaces A with {new:.3}.",
        rejected.len()
    );
    say!(
        out,
        "The first cycle keeps the original A at {best} with objective {value}."
    );
    if out.folder().is_some() {
        out.write_svg(
            "artificial_bee_colony.svg",
            &cycle_svg(cycle, &sources, &visits, &rejected, new),
        )?;
    }
    Ok(())
}

/// Compare source probabilities with the onlookers' choices and show the four rejected neighbors.
fn cycle_svg(
    cycle: &ArtificialBeeColonyIteration,
    sources: &Array2<f64>,
    visits: &[usize; 5],
    rejected: &[ArrayView1<'_, f64>],
    new: ArrayView1<'_, f64>,
) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let blue_text = hex(darker_color(item_color(0), 0.75));
    let purple = hex(item_color(3));
    let ink = "#12283d";
    let gray = "#425872";
    let title = "Why does the scout replace the best source?";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="700" viewBox="0 0 1060 700">
<title>{title}</title>
<desc>The artificial bee colony visits A most often. A scout replaces A after four failed trials. The original design remains the best observation.</desc>
<rect width="1060" height="700" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="530" y="41" font-size="29">{title}</text>
<text x="530" y="77" fill="{gray}" font-size="19">Lower <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>, <tspan font-style="italic">y</tspan>) <tspan stroke="{gray}" stroke-width="0.6">=</tspan> <tspan font-style="italic">x</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7" stroke="{gray}" stroke-width="0.6"> + </tspan><tspan font-style="italic">y</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> raises the chance of a visit. Gray curves show equal <tspan font-style="italic">f</tspan>.</tspan></text>
<g font-size="23">
<text x="256" y="125">Five onlookers choose sources</text>
<text x="809" y="125">A reaches the limit of four failures</text>
</g>
<rect x="41" y="186" width="430" height="68" fill="#edf5fb"/>
<g fill="{gray}">
<text x="77" y="166">Source</text>
<text x="151" y="166" font-style="italic">f</text>
<text x="294" y="166">Probability</text>
<text x="438" y="166">Visits</text>
<text x="256" y="568">Each draw uses weights 1 / (1 <tspan stroke="{gray}" stroke-width="0.6">+</tspan> <tspan font-style="italic">f</tspan>).</text>
</g>"##
    );
    for i in 0..=5 {
        write!(
            svg,
            r##"<path d="M41 {}H471" stroke="#d7e0e9" stroke-width="1.2"/>"##,
            186 + 68 * i
        )
        .unwrap();
    }
    for (i, label) in ["A", "B", "C", "D", "E"].iter().enumerate() {
        let color = if i == 0 { blue_text.as_str() } else { gray };
        let row = 220 + 68 * i;
        let f = sources.row(i).dot(&sources.row(i));
        let p = cycle.onlooker_probabilities[i];
        let width = 242.0 * p;
        write!(
            svg,
            r#"<g fill="{color}" transform="translate(0 {row})">
<text x="77" y="6" font-size="20">{label}</text>
<text x="151" y="6">{f:.3}</text>
<rect x="201" y="-10" width="{width:.2}" height="20" fill="{blue}"/>
<text x="{:.2}" y="6" text-anchor="start">{:.1}%</text>
<text x="438" y="6" font-size="20">{}</text>
</g>"#,
            211.0 + width,
            100.0 * p,
            visits[i]
        )
        .unwrap();
    }

    // One design unit spans 68 pixels on each axis. A level f has radius sqrt(f).
    let x = |v: f64| 809.0 + 68.0 * v;
    let y = |v: f64| 352.0 - 68.0 * v;
    svg.push_str(r##"<defs><clipPath id="box"><rect x="605" y="148" width="408" height="408"/></clipPath></defs>
<g clip-path="url(#box)" fill="none" stroke="#bbc7d5" stroke-width="1.25">"##);
    for f in [0.5_f64, 2., 4., 6., 9., 12.] {
        write!(
            svg,
            r#"<circle cx="809" cy="352" r="{:.2}"/>"#,
            68.0 * f.sqrt()
        )
        .unwrap();
    }
    svg.push_str(
        r##"</g><rect x="605" y="148" width="408" height="408" fill="none" stroke="#cdd8e3"/>
<text x="809" y="609" font-style="italic">x</text>
<text x="545" y="357" font-style="italic">y</text>"##,
    );
    for tick in -3..=3 {
        let label = tick.to_string().replace(
            '-',
            &format!(r#"<tspan stroke="{ink}" stroke-width="0.65">−</tspan>"#),
        );
        write!(svg, r#"<text x="{}" y="581">{label}</text><text x="591" y="{}" text-anchor="end">{label}</text>"#,x(f64::from(tick)),y(f64::from(tick))+6.).unwrap();
    }

    let old = sources.row(0);
    let value = old.dot(&old);
    let (ax, ay) = (x(old[0]), y(old[1]));
    let (nx, ny) = (x(new[0]), y(new[1]));
    let halo = r#"stroke="white" stroke-width="4" stroke-linejoin="round" paint-order="stroke""#;

    // Bend the replacement arrow around B so that it connects only the two designs at A.
    write!(svg, r#"<path d="M{ax} {ay}Q{nx} {ay} {nx} {}" fill="none" stroke="{purple}" stroke-width="2.4" stroke-dasharray="7 5"/>
<g transform="translate({nx} {ny})" fill="{purple}">
<path d="M0 15L-6 29H6Z"/>
<path d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="2"/>
<rect x="17" y="-26" width="270" height="24" fill="white"/>
<text x="21" y="-8" text-anchor="start" {halo}>New A resets failures from {} to {}</text>
</g>"#, ny + 25.0, rejected.len(),cycle.failures[0]).unwrap();

    // Each rejected neighbor shares one coordinate with A.
    write!(
        svg,
        r#"<g stroke="{blue}" stroke-width="1.8" opacity="0.62">"#
    )
    .unwrap();
    for trial in rejected {
        write!(
            svg,
            r#"<path d="M{ax} {ay}L{} {}"/>"#,
            x(trial[0]),
            y(trial[1])
        )
        .unwrap();
    }
    svg.push_str("</g>");
    for (i, label) in ["B", "C", "D", "E"].into_iter().enumerate() {
        let p = sources.row(i + 1);
        // A trial line passes behind C. Leave a wider gap around that source.
        let radius = if label == "C" { 12 } else { 8 };
        write!(
            svg,
            r#"<g transform="translate({} {})" fill="{gray}">
<circle r="{radius}" fill="white"/>
<circle r="6.25"/>
<text y="-14" {halo}>{label}</text>
</g>"#,
            x(p[0]),
            y(p[1])
        )
        .unwrap();
    }
    for trial in rejected {
        write!(svg, r#"<path transform="translate({} {})" d="M-6 -6L6 6M-6 6L6 -6" fill="none" stroke="{blue}" stroke-width="3"/>"#,x(trial[0]),y(trial[1])).unwrap();
    }
    write!(svg, r##"<text x="844" y="266" text-anchor="start" fill="{blue_text}" {halo}>A’s four<tspan x="844" dy="22">rejected trials</tspan></text>
<g transform="translate({ax} {ay})">
<circle r="10" fill="{blue}" stroke="white" stroke-width="2"/>
<text x="-77" y="35" fill="{blue_text}" {halo}>Best design A</text>
</g>
<g font-size="19">
<text x="530" y="643">The map shows only A’s trials. One employed bee and three onlookers fail to improve A.</text>
<text x="530" y="675" fill="{blue_text}">The scout replaces A. The colony keeps the original A as its best design (<tspan font-style="italic">f</tspan> <tspan stroke="{blue_text}" stroke-width="0.65">=</tspan> {value}).</text>
</g></g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: sources.nrows() + rejected.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
